//! Interactive viewer: winit window + Vulkan swapchain + egui UI (Blender-like).

use crate::camera::OrbitCamera;
use crate::pt::{self, live::LiveRender, Backend, DeviceSpec, RenderJob, ViewTransform};
use crate::viewport::{Shading, ViewSettings, Viewport, FRAMES};
use crate::vk::{barrier, Ctx, GpuInfo};
use crate::ViewArgs;
use anyhow::{anyhow, Context as _, Result};
use ash::vk;
use cvformat::Scene;
use glam::{Vec3, Vec4};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::HashSet;
use std::io::BufRead;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

pub fn run(args: ViewArgs) -> Result<()> {
    let el = EventLoop::new()?;
    let mut app = App { args, st: None, err: None };
    el.run_app(&mut app)?;
    if let Some(e) = app.err {
        return Err(e);
    }
    Ok(())
}

struct App {
    args: ViewArgs,
    st: Option<State>,
    err: Option<anyhow::Error>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.st.is_none() {
            match State::new(el, &self.args) {
                Ok(s) => self.st = Some(s),
                Err(e) => {
                    self.err = Some(e);
                    el.exit();
                }
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let Some(st) = &mut self.st {
            if let Err(e) = st.on_event(el, event) {
                self.err = Some(e);
                el.exit();
            }
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if let Some(st) = &mut self.st {
            if st.autotest.is_some() {
                // Off-screen window (CV_AUTOTEST): Windows sends no redraws, drive frames here.
                el.set_control_flow(winit::event_loop::ControlFlow::Poll);
                if let Err(e) = st.on_event(el, WindowEvent::RedrawRequested) {
                    self.err = Some(e);
                    el.exit();
                }
            } else {
                st.window.request_redraw();
            }
        }
    }

    fn exiting(&mut self, _el: &ActiveEventLoop) {
        if let Some(mut st) = self.st.take() {
            st.destroy();
        }
    }
}

// --------------------------------------------------------------------------- state

enum Action {
    OpenDialog,
    Open(PathBuf),
    Render,
    CancelRender,
    SaveRender,
    FrameAll,
    FrameSelected,
    Select(Option<u32>),
    SceneCamera,
    ToggleRenderMode,
    SaveView,
    Quit,
}

struct Loader {
    status: Arc<Mutex<String>>,
    rx: std::sync::mpsc::Receiver<Result<(PathBuf, Scene)>>,
}

struct RenderUi {
    /// Per GPU: 0 = off, 1 = Vulkan, 2 = CUDA.
    dev_mode: Vec<u8>,
    spp: u32,
    bounces: u32,
    width: u32,
    height: u32,
    percent: u32,
    clamp: f32,
    agx: bool,
    scene_camera: bool,
    exposure: f32,
    live_scale: u32,
    live_move_scale: u32,
    contrast: f32,
    denoise: bool,
}

#[derive(Default)]
struct Input {
    mmb: bool,
    rmb: bool,
    lmb_press: Option<(f64, f64)>,
    cursor: (f64, f64),
    shift: bool,
    ctrl: bool,
    alt: bool,
    /// Alt + left mouse = orbit (for mice/trackpads without a middle button).
    alt_lmb: bool,
    held: HashSet<KeyCode>,
    nav_active: bool,
}

struct State {
    window: Arc<Window>,
    ctx: Ctx,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swap_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    sc_images: Vec<vk::Image>,
    sc_views: Vec<vk::ImageView>,
    sc_extent: vk::Extent2D,
    sc_format: vk::Format,
    render_done: Vec<vk::Semaphore>,
    image_avail: Vec<vk::Semaphore>,
    fences: Vec<vk::Fence>,
    cmds: Vec<vk::CommandBuffer>,
    frame: usize,
    need_resize: bool,
    vsync: bool,
    viewport: Viewport,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_r: Option<egui_ash_renderer::Renderer<egui_ash_renderer::allocator::GpuAllocator>>,
    free_tex: Vec<Vec<egui::TextureId>>,
    cam: OrbitCamera,
    set: ViewSettings,
    scene: Option<Arc<Scene>>,
    scene_path: Option<PathBuf>,
    loader: Option<Loader>,
    status: String,
    gpus: Vec<GpuInfo>,
    cuda_gpus: usize,
    rui: RenderUi,
    job: Option<RenderJob>,
    live: Option<LiveRender>,
    live_scene: usize,
    live_tex: Option<egui::TextureHandle>,
    live_ver: u64,
    live_tick: Instant,
    cam_key: Vec<f32>,
    cam_moved: Instant,
    prev_shading: Shading,
    dn_job: Option<std::thread::JoinHandle<(u32, u32, Vec<u8>)>>,
    dn_gen: u64,
    dn_spp: f32,
    live_img: Option<(u32, u32, Vec<u8>)>,
    render_tex: Option<egui::TextureHandle>,
    render_ver: u64,
    render_tick: Instant,
    show_render: bool,
    show_outliner: bool,
    show_props: bool,
    show_help: bool,
    filter: String,
    filtered: Vec<u32>,
    filter_key: (String, usize),
    input: Input,
    central: egui::Rect,
    last: Instant,
    frame_ms: f32,
    fly_speed: f32,
    actions: Vec<Action>,
    autotest: Option<u32>,
    frames_drawn: u32,
}

impl State {
    fn new(el: &ActiveEventLoop, args: &ViewArgs) -> Result<State> {
        let autotest: Option<u32> = std::env::var("CV_AUTOTEST").ok().and_then(|v| v.parse().ok());
        let attrs = Window::default_attributes()
            .with_title("ClaudeView")
            .with_inner_size(winit::dpi::LogicalSize::new(1600.0, 900.0))
            .with_visible(true);
        // Autotest: a real (visible) window, but placed far off-screen.
        let attrs = if autotest.is_some() { attrs.with_position(winit::dpi::PhysicalPosition::new(-20000, -20000)) } else { attrs };
        let window = Arc::new(el.create_window(attrs)?);
        let dh = window.display_handle()?.as_raw();
        let wh = window.window_handle()?.as_raw();
        let exts = ash_window::enumerate_required_extensions(dh)?.to_vec();
        let (ctx, _) = Ctx::new(args.gpu, &exts, None)?;
        let surface = unsafe { ash_window::create_surface(&ctx.entry, &ctx.instance, dh, wh, None)? };
        let surface_loader = ash::khr::surface::Instance::new(&ctx.entry, &ctx.instance);
        let ok = unsafe { surface_loader.get_physical_device_surface_support(ctx.pdev, ctx.qfamily, surface)? };
        if !ok {
            return Err(anyhow!("GPU {} cannot present to this window; try --gpu 0", ctx.info.index));
        }
        let swap_loader = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);
        let dev = &ctx.device;
        let mut image_avail = Vec::new();
        let mut fences = Vec::new();
        for _ in 0..FRAMES {
            unsafe {
                image_avail.push(dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
                fences.push(dev.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)?);
            }
        }
        let cmds = unsafe {
            dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(ctx.pool).command_buffer_count(FRAMES as u32))?
        };
        let viewport = Viewport::new(&ctx)?;
        let egui_ctx = egui::Context::default();
        setup_style(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(ctx.limits.max_image_dimension2_d as usize),
        );
        let gpus = crate::vk::list_gpus().unwrap_or_default();
        let cuda_gpus = pt::cuda_ffi::devices().map(|d| d.len()).unwrap_or(0);
        let mut st = State {
            window,
            surface_loader,
            surface,
            swap_loader,
            swapchain: vk::SwapchainKHR::null(),
            sc_images: vec![],
            sc_views: vec![],
            sc_extent: vk::Extent2D::default(),
            sc_format: vk::Format::B8G8R8A8_SRGB,
            render_done: vec![],
            image_avail,
            fences,
            cmds,
            frame: 0,
            need_resize: false,
            vsync: !args.no_vsync,
            viewport,
            egui_ctx,
            egui_state,
            egui_r: None,
            free_tex: vec![Vec::new(); FRAMES],
            cam: OrbitCamera::default(),
            set: ViewSettings { shading: Shading::parse(&args.shading), ..Default::default() },
            scene: None,
            scene_path: None,
            loader: None,
            status: String::new(),
            rui: RenderUi {
                dev_mode: (0..gpus.len()).map(|_| if cuda_gpus > 0 { 2 } else { 1 }).collect(),
                spp: 128,
                bounces: 8,
                width: 1920,
                height: 1080,
                percent: 100,
                clamp: 10.0,
                agx: true,
                scene_camera: true,
                exposure: 0.0,
                live_scale: 100,
                live_move_scale: 25,
                contrast: 1.0,
                denoise: true,
            },
            gpus,
            cuda_gpus,
            job: None,
            live: None,
            live_scene: 0,
            live_tex: None,
            live_ver: u64::MAX,
            live_tick: Instant::now(),
            cam_key: Vec::new(),
            cam_moved: Instant::now(),
            prev_shading: Shading::Solid,
            dn_job: None,
            dn_gen: u64::MAX,
            dn_spp: 0.0,
            live_img: None,
            render_tex: None,
            render_ver: u64::MAX,
            render_tick: Instant::now(),
            show_render: false,
            show_outliner: true,
            show_props: true,
            show_help: false,
            filter: String::new(),
            filtered: vec![],
            filter_key: (String::from("\u{0}"), 0),
            input: Input::default(),
            central: egui::Rect::NOTHING,
            last: Instant::now(),
            frame_ms: 0.0,
            fly_speed: 1.0,
            actions: vec![],
            autotest,
            frames_drawn: 0,
            ctx,
        };
        st.create_swapchain()?;
        let renderer = egui_ash_renderer::Renderer::with_gpu_allocator(
            (*st.ctx.allocator).clone(),
            st.ctx.device.clone(),
            egui_ash_renderer::RenderMode::DynamicRendering(egui_ash_renderer::DynamicRendering {
                color_attachment_format: st.sc_format,
                depth_attachment_format: None,
                stencil_attachment_format: None,
            }),
            egui_ash_renderer::Options {
                in_flight_frames: FRAMES,
                enable_depth_test: false,
                enable_depth_write: false,
                srgb_framebuffer: is_srgb(st.sc_format),
            },
        )
        .map_err(|e| anyhow!("egui renderer: {e}"))?;
        st.egui_r = Some(renderer);
        if let Some(f) = &args.file {
            st.actions.push(Action::Open(f.clone()));
            if args.scene_camera {
                st.actions.push(Action::SceneCamera);
            }
        }
        if let Some(d) = &args.render_devices {
            let specs = pt::parse_devices(d, Backend::Cuda)?;
            st.rui.dev_mode.iter_mut().for_each(|m| *m = 0);
            for sp in specs {
                if let Some(m) = st.rui.dev_mode.get_mut(sp.gpu) {
                    *m = if sp.backend == Backend::Cuda { 2 } else { 1 };
                }
            }
        }
        st.status = format!("GPU {}: {}", st.ctx.info.index, st.ctx.info.name);
        Ok(st)
    }

    fn create_swapchain(&mut self) -> Result<()> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        unsafe {
            // Wait for our own frames only: vkDeviceWaitIdle may also wait on the
            // presentation engine, which can stall (e.g. occluded windows).
            self.wait_frames()?;
            trace("swapchain: frames idle");
            let caps = self.surface_loader.get_physical_device_surface_capabilities(self.ctx.pdev, self.surface)?;
            let formats = self.surface_loader.get_physical_device_surface_formats(self.ctx.pdev, self.surface)?;
            let fmt = formats
                .iter()
                .find(|f| f.format == vk::Format::B8G8R8A8_SRGB)
                .or_else(|| formats.iter().find(|f| f.format == vk::Format::R8G8B8A8_SRGB))
                .unwrap_or(&formats[0]);
            let modes = self.surface_loader.get_physical_device_surface_present_modes(self.ctx.pdev, self.surface)?;
            let mode = if self.vsync {
                vk::PresentModeKHR::FIFO
            } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                vk::PresentModeKHR::MAILBOX
            } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
                vk::PresentModeKHR::IMMEDIATE
            } else {
                vk::PresentModeKHR::FIFO
            };
            let extent = if caps.current_extent.width != u32::MAX {
                caps.current_extent
            } else {
                vk::Extent2D {
                    width: size.width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: size.height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            };
            if extent.width == 0 || extent.height == 0 {
                return Ok(());
            }
            let mut count = caps.min_image_count + 1;
            if caps.max_image_count > 0 {
                count = count.min(caps.max_image_count);
            }
            let old = self.swapchain;
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(fmt.format)
                .image_color_space(fmt.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | (caps.supported_usage_flags & vk::ImageUsageFlags::TRANSFER_SRC),
                )
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(mode)
                .clipped(true)
                .old_swapchain(old);
            trace("swapchain: create");
            self.swapchain = self.swap_loader.create_swapchain(&info, None)?;
            trace("swapchain: created");
            for v in self.sc_views.drain(..) {
                self.ctx.device.destroy_image_view(v, None);
            }
            for s in self.render_done.drain(..) {
                self.ctx.device.destroy_semaphore(s, None);
            }
            if old != vk::SwapchainKHR::null() {
                self.swap_loader.destroy_swapchain(old, None);
            }
            self.sc_images = self.swap_loader.get_swapchain_images(self.swapchain)?;
            for &img in &self.sc_images {
                self.sc_views.push(self.ctx.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(fmt.format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )?);
                self.render_done.push(self.ctx.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
            }
            self.sc_extent = extent;
            self.sc_format = fmt.format;
        }
        self.viewport.ensure_targets(&self.ctx, self.sc_extent.width, self.sc_extent.height)?;
        self.need_resize = false;
        Ok(())
    }

    fn wait_frames(&self) -> Result<()> {
        unsafe { self.ctx.device.wait_for_fences(&self.fences, true, 5_000_000_000)? };
        Ok(())
    }

    fn destroy(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        self.live = None;
        if let Some(j) = self.job.take() {
            j.cancel();
            j.wait();
        }
        self.egui_r = None;
        self.viewport.destroy(&self.ctx);
        unsafe {
            let d = &self.ctx.device;
            for v in self.sc_views.drain(..) {
                d.destroy_image_view(v, None);
            }
            for s in self.render_done.drain(..).chain(self.image_avail.drain(..)) {
                d.destroy_semaphore(s, None);
            }
            for f in self.fences.drain(..) {
                d.destroy_fence(f, None);
            }
            self.swap_loader.destroy_swapchain(self.swapchain, None);
            self.surface_loader.destroy_surface(self.surface, None);
        }
        self.ctx.destroy();
    }

    // ----------------------------------------------------------------------- events

    fn in_viewport(&self, p: (f64, f64)) -> bool {
        let ppp = self.egui_ctx.pixels_per_point() as f64;
        self.central.contains(egui::pos2((p.0 / ppp) as f32, (p.1 / ppp) as f32))
    }

    /// Is the pointer over UI (side panels, menus, floating windows) rather than the 3D view?
    /// (egui's own is_pointer_over_egui() is also true over the central viewport panel.)
    fn pointer_over_ui(&self) -> bool {
        let ppp = self.egui_ctx.pixels_per_point();
        let p = egui::pos2(self.input.cursor.0 as f32 / ppp, self.input.cursor.1 as f32 / ppp);
        if !self.central.contains(p) {
            return true;
        }
        self.egui_ctx.layer_id_at(p).map(|l| l.order != egui::Order::Background).unwrap_or(false)
    }

    fn on_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
        let resp = self.egui_state.on_window_event(&self.window, &event);
        let egui_ptr = self.pointer_over_ui() && !self.input.nav_active;
        let egui_kbd = self.egui_ctx.egui_wants_keyboard_input();
        match event {
            WindowEvent::CloseRequested => {
                if let Some(j) = &self.job {
                    j.cancel();
                }
                el.exit();
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => self.need_resize = true,
            WindowEvent::RedrawRequested => {
                self.frame()?;
                if self.autotest.map(|n| self.frames_drawn >= n).unwrap_or(false) {
                    println!(
                        "autotest: {} frames, last frame {:.2} ms, visible {}, tris {:.2} M",
                        self.frames_drawn,
                        self.frame_ms,
                        self.viewport.stats.visible,
                        self.viewport.stats.triangles as f64 / 1e6
                    );
                    el.exit();
                }
            }
            WindowEvent::DroppedFile(p) => self.actions.push(Action::Open(p)),
            WindowEvent::ModifiersChanged(m) => {
                self.input.shift = m.state().shift_key();
                self.input.ctrl = m.state().control_key();
                self.input.alt = m.state().alt_key();
            }
            WindowEvent::Focused(false) => {
                self.input.held.clear();
                self.input.mmb = false;
                self.input.rmb = false;
                self.input.alt_lmb = false;
                self.input.nav_active = false;
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                let can_start = !egui_ptr && self.in_viewport(self.input.cursor);
                match button {
                    MouseButton::Middle => {
                        self.input.mmb = pressed && (can_start || self.input.mmb);
                    }
                    MouseButton::Right => {
                        self.input.rmb = pressed && (can_start || self.input.rmb);
                    }
                    MouseButton::Left => {
                        if pressed && can_start && self.input.alt {
                            self.input.alt_lmb = true;
                            self.input.mmb = true;
                        } else if !pressed && self.input.alt_lmb {
                            self.input.alt_lmb = false;
                            self.input.mmb = false;
                        } else if pressed && can_start {
                            self.input.lmb_press = Some(self.input.cursor);
                        } else if !pressed {
                            if let Some(p) = self.input.lmb_press.take() {
                                let c = self.input.cursor;
                                if (p.0 - c.0).abs() + (p.1 - c.1).abs() < 5.0 {
                                    self.pick_at(c);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                self.input.nav_active = self.input.mmb || self.input.rmb;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (dx, dy) = ((position.x - self.input.cursor.0) as f32, (position.y - self.input.cursor.1) as f32);
                self.input.cursor = (position.x, position.y);
                if self.input.mmb {
                    if self.input.shift {
                        let h = self.central.height() * self.egui_ctx.pixels_per_point();
                        self.cam.pan(dx, dy, h);
                    } else if self.input.ctrl {
                        self.cam.zoom(1.0 + dy * 0.005);
                    } else {
                        self.cam.orbit(dx, dy);
                    }
                } else if self.input.rmb {
                    self.cam.look(dx, dy);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !egui_ptr && self.in_viewport(self.input.cursor) {
                    let s = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                    };
                    if self.input.rmb {
                        self.fly_speed = (self.fly_speed * 1.2f32.powf(s)).clamp(0.01, 100.0);
                    } else {
                        self.cam.zoom(0.85f32.powf(s));
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    if pressed {
                        self.input.held.insert(code);
                    } else {
                        self.input.held.remove(&code);
                    }
                    if pressed && !event.repeat && !egui_kbd && !resp.consumed {
                        self.on_key(code);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn on_key(&mut self, code: KeyCode) {
        let ctrl = self.input.ctrl;
        match code {
            KeyCode::Numpad1 | KeyCode::Digit1 => self.cam.set_axis_view(if ctrl { 90.0 } else { -90.0 }, 0.0),
            KeyCode::Numpad3 | KeyCode::Digit3 => self.cam.set_axis_view(if ctrl { 180.0 } else { 0.0 }, 0.0),
            KeyCode::Numpad7 | KeyCode::Digit7 => self.cam.set_axis_view(-90.0, if ctrl { -90.0 } else { 90.0 }),
            KeyCode::Numpad5 | KeyCode::Digit5 => self.cam.ortho = !self.cam.ortho,
            KeyCode::Numpad0 | KeyCode::Digit0 => self.actions.push(Action::SceneCamera),
            KeyCode::Numpad4 | KeyCode::Digit4 => self.cam.yaw += 15f32.to_radians(),
            KeyCode::Numpad6 | KeyCode::Digit6 => self.cam.yaw -= 15f32.to_radians(),
            KeyCode::Numpad8 | KeyCode::Digit8 => self.cam.orbit(0.0, -15f32.to_radians() / 0.006),
            KeyCode::Numpad2 | KeyCode::Digit2 => self.cam.orbit(0.0, 15f32.to_radians() / 0.006),
            KeyCode::NumpadAdd | KeyCode::Equal => self.cam.zoom(0.8),
            KeyCode::NumpadSubtract | KeyCode::Minus => self.cam.zoom(1.25),
            KeyCode::Home => self.actions.push(Action::FrameAll),
            KeyCode::NumpadDecimal | KeyCode::Period | KeyCode::KeyF => self.actions.push(Action::FrameSelected),
            KeyCode::F12 if ctrl => self.actions.push(Action::Render),
            KeyCode::F12 => self.actions.push(Action::ToggleRenderMode),
            KeyCode::KeyS if ctrl => self.actions.push(Action::SaveView),
            KeyCode::KeyZ if self.input.shift => self.set.wire_overlay = !self.set.wire_overlay,
            KeyCode::KeyZ => {
                self.set.shading = match self.set.shading {
                    Shading::Solid => Shading::Material,
                    Shading::Material => Shading::Wire,
                    Shading::Rendered => Shading::Rendered,
                    Shading::Wire => Shading::Solid,
                }
            }
            KeyCode::KeyT => self.show_outliner = !self.show_outliner,
            KeyCode::KeyN => self.show_props = !self.show_props,
            KeyCode::KeyO if ctrl => self.actions.push(Action::OpenDialog),
            KeyCode::Escape if self.set.shading == Shading::Rendered => self.actions.push(Action::ToggleRenderMode),
            KeyCode::Escape => {
                if self.job.as_ref().map(|j| !j.progress.done()).unwrap_or(false) {
                    self.actions.push(Action::CancelRender);
                } else if self.show_render {
                    self.show_render = false;
                } else {
                    self.actions.push(Action::Select(None));
                }
            }
            KeyCode::F1 => self.show_help = !self.show_help,
            _ => {}
        }
    }

    fn viewport_rect_px(&self) -> [f32; 4] {
        let ppp = self.egui_ctx.pixels_per_point();
        let r = if self.central.is_positive() {
            self.central
        } else {
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(self.sc_extent.width as f32 / ppp, self.sc_extent.height as f32 / ppp))
        };
        [r.min.x * ppp, r.min.y * ppp, r.width() * ppp, r.height() * ppp]
    }

    fn pick_at(&mut self, c: (f64, f64)) {
        let Some(scene) = self.scene.clone() else { return };
        let r = self.viewport_rect_px();
        let ndc = glam::Vec2::new(((c.0 as f32 - r[0]) / r[2]) * 2.0 - 1.0, 1.0 - ((c.1 as f32 - r[1]) / r[3]) * 2.0);
        let inv = self.cam.view_proj(r[2] / r[3]).inverse();
        let p0 = inv * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
        let p1 = inv * Vec4::new(ndc.x, ndc.y, 0.01, 1.0);
        let a = p0.truncate() / p0.w;
        let b = p1.truncate() / p1.w;
        let hit = crate::pick::pick(&scene, a, (b - a).normalize());
        self.actions.push(Action::Select(hit.map(|h| h.0)));
    }

    // ----------------------------------------------------------------------- frame

    fn frame(&mut self) -> Result<()> {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(0.1);
        self.last = now;
        self.frame_ms = self.frame_ms * 0.9 + dt * 1000.0 * 0.1;
        self.poll_background()?;
        self.fly(dt);
        trace("frame begin");
        if self.need_resize {
            trace("recreate swapchain");
            self.create_swapchain()?;
            trace("recreated");
        }
        if self.sc_extent.width == 0 || self.swapchain == vk::SwapchainKHR::null() {
            return Ok(());
        }
        let f = self.frame;
        let dev = self.ctx.device.clone();
        unsafe { dev.wait_for_fences(&[self.fences[f]], true, u64::MAX)? };
        trace("fence ok");
        let to_free = std::mem::take(&mut self.free_tex[f]);
        if !to_free.is_empty() {
            let r = self.egui_r.as_mut().unwrap();
            for id in to_free {
                r.free_texture(id).map_err(|e| anyhow!("{e}"))?;
            }
        }

        // UI
        if std::env::var_os("CV_AUTOTEST_MOVE").is_some() && self.autotest.map(|n| self.frames_drawn < n / 2).unwrap_or(false) && self.loader.is_none() {
            self.cam.orbit(4.0, 0.0);
        }
        self.update_render_texture();
        self.update_live();
        let raw = self.egui_state.take_egui_input(&self.window);
        let ectx = self.egui_ctx.clone();
        let mut out = ectx.run_ui(raw, |ui| self.ui(ui));
        self.egui_state.handle_platform_output(&self.window, out.platform_output);
        let prims = ectx.tessellate(out.shapes, out.pixels_per_point);
        let mut deltas = std::mem::take(&mut out.textures_delta);
        let set: Vec<(egui::TextureId, egui::epaint::ImageDelta)> = std::mem::take(&mut deltas.set)
            .into_iter()
            .flat_map(|(id, ds)| ds.into_iter().map(move |d| (id, d)))
            .collect();
        {
            let r = self.egui_r.as_mut().unwrap();
            for (id, d) in &set {
                r.set_texture(self.ctx.queue, self.ctx.pool, *id, d).map_err(|e| anyhow!("{e}"))?;
            }
        }
        self.free_tex[f] = std::mem::take(&mut deltas.free).into_iter().collect();
        self.run_actions()?;
        trace("ui done, acquire");
        let idx = unsafe {
            match self.swap_loader.acquire_next_image(self.swapchain, u64::MAX, self.image_avail[f], vk::Fence::null()) {
                Ok((i, sub)) => {
                    if sub {
                        self.need_resize = true;
                    }
                    i as usize
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.need_resize = true;
                    return Ok(());
                }
                Err(e) => return Err(e.into()),
            }
        };
        trace("acquired");
        let cmd = self.cmds[f];
        let rect = self.viewport_rect_px();
        unsafe {
            dev.reset_fences(&[self.fences[f]])?;
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        }
        self.viewport.ensure_targets(&self.ctx, self.sc_extent.width, self.sc_extent.height)?;
        self.viewport.record(&self.ctx, cmd, f, &self.cam, &self.set, rect);
        let (src, ext) = self.viewport.resolve_image().unwrap();
        let sc_img = self.sc_images[idx];
        let color = vk::ImageAspectFlags::COLOR;
        let xfer_w = (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
        let att = (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ);
        barrier(&dev, cmd, sc_img, color, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::NONE), xfer_w, (0, 1));
        unsafe {
            let sub = vk::ImageSubresourceLayers { aspect_mask: color, mip_level: 0, base_array_layer: 0, layer_count: 1 };
            let w = ext.width.min(self.sc_extent.width) as i32;
            let h = ext.height.min(self.sc_extent.height) as i32;
            dev.cmd_blit_image(
                cmd,
                src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                sc_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::ImageBlit {
                    src_subresource: sub,
                    src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: w, y: h, z: 1 }],
                    dst_subresource: sub,
                    dst_offsets: [vk::Offset3D::default(), vk::Offset3D { x: w, y: h, z: 1 }],
                }],
                vk::Filter::NEAREST,
            );
        }
        barrier(&dev, cmd, sc_img, color, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, xfer_w, att, (0, 1));
        let catt = [vk::RenderingAttachmentInfo::default()
            .image_view(self.sc_views[idx])
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        unsafe {
            dev.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: self.sc_extent })
                    .layer_count(1)
                    .color_attachments(&catt),
            );
        }
        self.egui_r
            .as_mut()
            .unwrap()
            .cmd_draw(cmd, self.sc_extent, out.pixels_per_point, &prims)
            .map_err(|e| anyhow!("{e}"))?;
        unsafe { dev.cmd_end_rendering(cmd) };
        // Autotest screenshot of the whole window (UI included) on the last frame.
        let shot = std::env::var_os("CV_AUTOTEST_SHOT").is_some()
            && self.autotest.map(|n| self.frames_drawn + 1 == n && self.loader.is_none()).unwrap_or(false);
        let mut shot_buf = None;
        let mut last_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let mut last_src = att;
        if shot {
            let bytes = (self.sc_extent.width * self.sc_extent.height * 4) as u64;
            let b = self.ctx.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST, gpu_allocator::MemoryLocation::GpuToCpu, "shot")?;
            barrier(&dev, cmd, sc_img, color, last_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, att,
                (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ), (0, 1));
            unsafe {
                dev.cmd_copy_image_to_buffer(cmd, sc_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, b.buf, &[vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: color, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: self.sc_extent.width, height: self.sc_extent.height, depth: 1 },
                }]);
            }
            last_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            last_src = (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ);
            shot_buf = Some(b);
        }
        barrier(&dev, cmd, sc_img, color, last_layout, vk::ImageLayout::PRESENT_SRC_KHR, last_src,
            (vk::PipelineStageFlags2::BOTTOM_OF_PIPE, vk::AccessFlags2::NONE), (0, 1));
        unsafe {
            dev.end_command_buffer(cmd)?;
            let waits = [self.image_avail[f]];
            let stages = [vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sigs = [self.render_done[idx]];
            let cmds = [cmd];
            dev.queue_submit(
                self.ctx.queue,
                &[vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&sigs)],
                self.fences[f],
            )?;
            trace("submitted, present");
            let scs = [self.swapchain];
            let idxs = [idx as u32];
            match self.swap_loader.queue_present(self.ctx.queue, &vk::PresentInfoKHR::default().wait_semaphores(&sigs).swapchains(&scs).image_indices(&idxs)) {
                Ok(sub) => {
                    if sub {
                        self.need_resize = true;
                    }
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.need_resize = true,
                Err(e) => return Err(e.into()),
            }
        }
        trace("presented");
        if let Some(mut b) = shot_buf {
            unsafe { dev.wait_for_fences(&[self.fences[f]], true, u64::MAX)? };
            let (w, h) = (self.sc_extent.width, self.sc_extent.height);
            let mut px = b.mapped()[..(w * h * 4) as usize].to_vec();
            if matches!(self.sc_format, vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM) {
                px.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
            }
            px.chunks_exact_mut(4).for_each(|p| p[3] = 255);
            let path = std::env::var("CV_AUTOTEST_SHOT").unwrap_or_default();
            image::RgbaImage::from_raw(w, h, px).unwrap().save(&path)?;
            b.destroy(&self.ctx);
        }
        self.frame = (f + 1) % FRAMES;
        if self.loader.is_none() {
            self.frames_drawn += 1;
        }
        Ok(())
    }

    fn fly(&mut self, dt: f32) {
        if self.egui_ctx.egui_wants_keyboard_input() || self.input.ctrl {
            return;
        }
        let h = &self.input.held;
        let any = |ks: &[KeyCode]| ks.iter().any(|k| h.contains(k));
        let mut v = Vec3::ZERO;
        if any(&[KeyCode::KeyW, KeyCode::ArrowUp]) {
            v.y += 1.0;
        }
        if any(&[KeyCode::KeyS, KeyCode::ArrowDown]) {
            v.y -= 1.0;
        }
        if any(&[KeyCode::KeyD, KeyCode::ArrowRight]) {
            v.x += 1.0;
        }
        if any(&[KeyCode::KeyA, KeyCode::ArrowLeft]) {
            v.x -= 1.0;
        }
        if any(&[KeyCode::KeyE, KeyCode::PageUp, KeyCode::Space]) {
            v.z += 1.0;
        }
        if any(&[KeyCode::KeyQ, KeyCode::PageDown]) {
            v.z -= 1.0;
        }
        if v != Vec3::ZERO {
            let boost = if self.input.shift { 4.0 } else { 1.0 };
            let base = (self.cam.dist * 0.5).max(2.0);
            self.cam.fly(v.normalize(), base * self.fly_speed * boost * dt);
        }
    }

    fn poll_background(&mut self) -> Result<()> {
        if let Some(l) = &self.loader {
            match l.rx.try_recv() {
                Ok(Ok((path, scene))) => {
                    self.loader = None;
                    let scene = Arc::new(scene);
                    let t = Instant::now();
                    self.wait_frames()?;
                    self.viewport.load_scene(&self.ctx, scene.clone())?;
                    self.status = format!(
                        "{}: {} objetos, {:.2} M triángulos (subida a GPU {:.2}s)",
                        path.file_name().unwrap_or_default().to_string_lossy(),
                        scene.instances.len(),
                        scene.total_triangles() as f64 / 1e6,
                        t.elapsed().as_secs_f32()
                    );
                    self.window.set_title(&format!("ClaudeView — {}", path.display()));
                    self.set.selected = None;
                    let rs = &scene.meta.render;
                    self.rui.spp = rs.samples.clamp(1, 4096);
                    self.rui.bounces = rs.max_bounces.clamp(1, 64);
                    self.rui.width = rs.width.max(16);
                    self.rui.height = rs.height.max(16);
                    self.rui.exposure = rs.exposure;
                    self.rui.agx = !rs.view_transform.eq_ignore_ascii_case("standard");
                    self.rui.contrast = pt::look_contrast(&rs.look);
                    self.rui.scene_camera = scene.meta.camera.is_some();
                    self.scene = Some(scene);
                    self.scene_path = Some(path);
                    self.filter_key.1 = usize::MAX;
                    let pending_cam = self.actions.iter().any(|a| matches!(a, Action::SceneCamera));
                    if !pending_cam {
                        self.frame_all();
                    }
                }
                Ok(Err(e)) => {
                    self.loader = None;
                    self.status = format!("Error: {e:#}");
                }
                Err(_) => {}
            }
        }
        Ok(())
    }

    fn frame_all(&mut self) {
        let Some(s) = &self.scene else { return };
        // Robust bounds: ignore far outliers (2%..98% of instance centers).
        let n = s.instances.len();
        if n == 0 {
            return;
        }
        let centers: Vec<Vec3> = s
            .instances
            .iter()
            .map(|i| {
                let m = &s.meta.meshes[i.mesh as usize];
                let (lo, hi) = cvformat::xform_aabb(&i.xform, m.aabb_min, m.aabb_max);
                (Vec3::from(lo) + Vec3::from(hi)) * 0.5
            })
            .collect();
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for axis in 0..3 {
            let mut v: Vec<f32> = centers.iter().map(|c| c[axis]).collect();
            v.sort_by(|a, b| a.total_cmp(b));
            lo[axis] = v[(n as f32 * 0.02) as usize];
            hi[axis] = v[((n as f32 * 0.98) as usize).min(n - 1)];
        }
        let full_lo = Vec3::from(s.meta.bounds_min);
        let full_hi = Vec3::from(s.meta.bounds_max);
        if n < 50 {
            lo = full_lo;
            hi = full_hi;
        }
        self.cam.frame(lo.max(full_lo), hi.min(full_hi));
    }

    fn run_actions(&mut self) -> Result<()> {
        for a in std::mem::take(&mut self.actions) {
            match a {
                Action::OpenDialog => {
                    if let Some(p) = rfd::FileDialog::new()
                        .set_title("Abrir escena")
                        .add_filter("Escenas", &["cvscene", "blend"])
                        .add_filter("ClaudeView", &["cvscene"])
                        .add_filter("Blender", &["blend"])
                        .pick_file()
                    {
                        self.open(p);
                    }
                }
                Action::Open(p) => self.open(p),
                Action::Render => self.start_render()?,
                Action::CancelRender => {
                    if let Some(j) = &self.job {
                        j.cancel();
                    }
                }
                Action::ToggleRenderMode => {
                    if self.set.shading == Shading::Rendered {
                        self.set.shading = self.prev_shading;
                    } else if self.scene.is_none() {
                        self.status = "Abre una escena primero".into();
                    } else {
                        self.prev_shading = self.set.shading;
                        self.set.shading = Shading::Rendered;
                        let has_cam = self.scene.as_ref().map(|s| s.meta.camera.is_some()).unwrap_or(false);
                        if self.rui.scene_camera && has_cam {
                            self.actions.push(Action::SceneCamera);
                        }
                    }
                }
                Action::SaveView => match &self.live_img {
                    Some((w, h, px)) if self.set.shading == Shading::Rendered => {
                        if let Some(p) = rfd::FileDialog::new().set_title("Guardar vista renderizada").add_filter("PNG", &["png"]).set_file_name("vista.png").save_file() {
                            let r = image::RgbaImage::from_raw(*w, *h, px.clone()).map(|i| i.save(&p));
                            self.status = match r {
                                Some(Ok(())) => format!("Vista guardada en {}", p.display()),
                                _ => "Error al guardar la vista".into(),
                            };
                        }
                    }
                    _ => self.status = "Pulsa F12 para renderizar la vista antes de guardarla".into(),
                },
                Action::SaveRender => {
                    if let Some(j) = &self.job {
                        if let Some(p) = rfd::FileDialog::new()
                            .set_title("Guardar render")
                            .add_filter("PNG", &["png"])
                            .add_filter("OpenEXR (HDR)", &["exr"])
                            .set_file_name("render.png")
                            .save_file()
                        {
                            let view = if self.rui.agx { ViewTransform::AgX } else { ViewTransform::Standard };
                            match pt::save_image(&p, &j.progress, self.rui.exposure, view, self.rui.contrast, self.rui.denoise) {
                                Ok(()) => self.status = format!("Render guardado en {}", p.display()),
                                Err(e) => self.status = format!("Error al guardar: {e:#}"),
                            }
                        }
                    }
                }
                Action::FrameAll => self.frame_all(),
                Action::FrameSelected => {
                    if let (Some(s), Some(i)) = (&self.scene, self.set.selected) {
                        let inst = &s.instances[i as usize];
                        let m = &s.meta.meshes[inst.mesh as usize];
                        let (lo, hi) = cvformat::xform_aabb(&inst.xform, m.aabb_min, m.aabb_max);
                        self.cam.frame(lo.into(), hi.into());
                    } else {
                        self.frame_all();
                    }
                }
                Action::Select(i) => self.set.selected = i,
                Action::SceneCamera => {
                    if let Some(c) = self.scene.as_ref().and_then(|s| s.meta.camera.clone()) {
                        let r = self.viewport_rect_px();
                        self.cam.set_from_scene(&c, r[2] / r[3].max(1.0));
                    } else if self.loader.is_some() {
                        // Scene still loading: retry next frame.
                        self.actions.push(Action::SceneCamera);
                        return Ok(());
                    }
                }
                Action::Quit => {
                    if let Some(j) = &self.job {
                        j.cancel();
                    }
                    std::process::exit(0);
                }
            }
        }
        Ok(())
    }

    fn open(&mut self, path: PathBuf) {
        let status = Arc::new(Mutex::new(format!("Cargando {}...", path.display())));
        let (tx, rx) = std::sync::mpsc::channel();
        let st = status.clone();
        std::thread::spawn(move || {
            let res = (|| -> Result<(PathBuf, Scene)> {
                let is_blend = path.extension().map(|e| e.eq_ignore_ascii_case("blend")).unwrap_or(false);
                let p = if is_blend {
                    let out = path.with_extension("cvscene");
                    *st.lock().unwrap() = "Convirtiendo .blend con Blender (headless)...".into();
                    let mut child = std::process::Command::new(crate::converter_exe())
                        .arg(&path)
                        .arg("-o")
                        .arg(&out)
                        .stdout(std::process::Stdio::piped())
                        .stderr(std::process::Stdio::null())
                        .spawn()
                        .context("no se pudo ejecutar blend2cv")?;
                    if let Some(o) = child.stdout.take() {
                        for line in std::io::BufReader::new(o).lines().map_while(Result::ok) {
                            *st.lock().unwrap() = format!("blend2cv: {}", line.trim());
                        }
                    }
                    if !child.wait()?.success() {
                        anyhow::bail!("la conversión falló (ver blend2cv)");
                    }
                    out
                } else {
                    path.clone()
                };
                *st.lock().unwrap() = format!("Leyendo {}...", p.display());
                Ok((p.clone(), Scene::load(&p)?))
            })();
            let _ = tx.send(res);
        });
        self.loader = Some(Loader { status, rx });
    }

    fn start_render(&mut self) -> Result<()> {
        let Some(scene) = self.scene.clone() else {
            self.status = "Abre una escena primero".into();
            return Ok(());
        };
        if let Some(j) = self.job.take() {
            j.cancel();
            j.wait();
        }
        let devices = self.selected_devices();
        if devices.is_empty() {
            self.status = "Selecciona al menos una GPU para renderizar".into();
            return Ok(());
        }
        let w = (self.rui.width * self.rui.percent / 100).max(16);
        let h = (self.rui.height * self.rui.percent / 100).max(16);
        let camera = match (&scene.meta.camera, self.rui.scene_camera) {
            (Some(c), true) => pt::CameraDesc::from_scene(c),
            _ => {
                let mut c = self.cam.desc(w as f32 / h as f32);
                // The viewport's vertical FOV is kept, the render aspect may differ.
                c.fov_y = self.cam.fov_y;
                c
            }
        };
        let cfg = pt::RenderConfig {
            width: w,
            height: h,
            spp: self.rui.spp.max(1),
            max_bounces: self.rui.bounces.max(1),
            clamp: self.rui.clamp,
            exposure: self.rui.exposure,
            view: if self.rui.agx { ViewTransform::AgX } else { ViewTransform::Standard },
            devices,
            camera,
            tile: 256,
        };
        self.job = Some(RenderJob::start(scene, cfg)?);
        self.render_ver = u64::MAX;
        self.show_render = true;
        Ok(())
    }

    fn selected_devices(&self) -> Vec<DeviceSpec> {
        self.rui
            .dev_mode
            .iter()
            .enumerate()
            .filter_map(|(i, m)| match m {
                1 => Some(DeviceSpec { backend: Backend::Vulkan, gpu: i }),
                2 => Some(DeviceSpec { backend: Backend::Cuda, gpu: i }),
                _ => None,
            })
            .collect()
    }

    /// Drives the live path-traced viewport ("Rendered" shading).
    fn update_live(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        let active = self.set.shading == Shading::Rendered && self.scene.is_some();
        if !active {
            if let Some(l) = &self.live {
                l.shared.pause.store(true, Relaxed);
            }
            return;
        }
        let scene = self.scene.clone().unwrap();
        let devices = self.selected_devices();
        if devices.is_empty() {
            self.live = None;
            return;
        }
        let rect = self.viewport_rect_px();
        let aspect = rect[2] / rect[3].max(1.0);
        let mut cfg = pt::RenderConfig {
            width: 16,
            height: 16,
            spp: 1,
            max_bounces: self.rui.bounces.max(1),
            clamp: self.rui.clamp,
            exposure: self.rui.exposure,
            view: if self.rui.agx { ViewTransform::AgX } else { ViewTransform::Standard },
            devices: devices.clone(),
            camera: {
                let mut c = self.cam.desc(aspect);
                c.fov_y = self.cam.fov_y;
                c
            },
            tile: 128,
        };
        let scene_id = Arc::as_ptr(&scene) as usize;
        if self.live.as_ref().map(|l| l.devices != devices || self.live_scene != scene_id).unwrap_or(true) {
            self.live = None; // joins the old workers
            self.live = Some(LiveRender::start(pt::TraceData::build(scene, &cfg), devices));
            self.live_scene = scene_id;
            self.live_tex = None;
            self.live_ver = u64::MAX;
        }
        let live = self.live.as_ref().unwrap();
        let f12_running = self.job.as_ref().map(|j| !j.progress.done()).unwrap_or(false);
        live.shared.pause.store(f12_running, Relaxed);

        // Lower resolution and fewer bounces while the camera moves (like Blender).
        let eye = self.cam.eye();
        let key = vec![eye.x, eye.y, eye.z, self.cam.target.x, self.cam.target.y, self.cam.target.z, self.cam.fov_y, self.cam.ortho as u8 as f32, rect[2], rect[3]];
        if key != self.cam_key {
            self.cam_key = key;
            self.cam_moved = Instant::now();
        }
        let moving = self.cam_moved.elapsed().as_millis() < 250;
        let scale = if moving { self.rui.live_move_scale } else { self.rui.live_scale } as f32 / 100.0;
        cfg.width = ((rect[2] * scale) as u32).max(16);
        cfg.height = ((rect[3] * scale) as u32).max(16);
        if moving {
            cfg.max_bounces = cfg.max_bounces.min(2);
        }
        let params = live.params_for(&cfg);
        let max_spp = self.rui.spp.max(1);
        live.set_view(params, cfg.width, cfg.height, max_spp);

        let view = if self.rui.agx { ViewTransform::AgX } else { ViewTransform::Standard };
        let (exposure, contrast) = (self.rui.exposure, self.rui.contrast);
        // Finished denoise job -> texture.
        if self.dn_job.as_ref().map(|h| h.is_finished()).unwrap_or(false) {
            if let Ok((w, h, px)) = self.dn_job.take().unwrap().join() {
                let img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &px);
                match &mut self.live_tex {
                    Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                    None => self.live_tex = Some(self.egui_ctx.load_texture("live", img, egui::TextureOptions::LINEAR)),
                }
                self.live_img = Some((w, h, px));
            }
        }
        let ver = live.shared.version.load(Relaxed);
        if self.rui.denoise {
            // Denoise in the background whenever the image improved enough (new view,
            // +60% samples, or finished), like Blender's viewport denoiser.
            if self.dn_job.is_none() && ver != self.live_ver {
                let film = live.shared.film.lock().unwrap();
                let spp = film.avg_samples();
                let done = spp >= max_spp as f32 - 0.01;
                let need = film.gen != self.dn_gen || spp >= self.dn_spp * 1.6 || (done && self.dn_spp < spp);
                if film.w > 0 && film.covered() && need {
                    let (w, h, px, aux) = (film.w, film.h, film.px.clone(), film.aux.clone());
                    self.dn_gen = film.gen;
                    self.dn_spp = spp;
                    self.live_ver = ver;
                    drop(film);
                    self.dn_job = Some(std::thread::spawn(move || {
                        let d = pt::denoise::denoise(w as usize, h as usize, &px, &aux);
                        (w, h, pt::tonemap_look(&d, exposure, view, contrast))
                    }));
                }
            }
        } else if ver != self.live_ver && self.live_tick.elapsed().as_millis() >= 30 {
            let film = live.shared.film.lock().unwrap();
            if film.w > 0 && (film.covered() || self.live_tex.is_none() || film.started.elapsed().as_millis() > 400) {
                let px = pt::tonemap_look(&film.px, exposure, view, contrast);
                let img = egui::ColorImage::from_rgba_unmultiplied([film.w as usize, film.h as usize], &px);
                self.live_img = Some((film.w, film.h, px));
                drop(film);
                match &mut self.live_tex {
                    Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                    None => self.live_tex = Some(self.egui_ctx.load_texture("live", img, egui::TextureOptions::LINEAR)),
                }
                self.live_ver = ver;
                self.live_tick = Instant::now();
            }
        }
    }

    fn update_render_texture(&mut self) {
        let Some(j) = &self.job else { return };
        let ver = j.progress.version.load(std::sync::atomic::Ordering::Relaxed);
        let done = j.progress.done();
        if ver == self.render_ver || (!done && self.render_tick.elapsed().as_millis() < 250) {
            return;
        }
        self.render_ver = ver;
        self.render_tick = Instant::now();
        let p = &j.progress;
        let px = {
            let film = p.film.lock().unwrap();
            pt::tonemap_look(&film, self.rui.exposure, if self.rui.agx { ViewTransform::AgX } else { ViewTransform::Standard }, self.rui.contrast)
        };
        let img = egui::ColorImage::from_rgba_unmultiplied([p.width as usize, p.height as usize], &px);
        match &mut self.render_tex {
            Some(t) if t.size() == [p.width as usize, p.height as usize] => t.set(img, egui::TextureOptions::LINEAR),
            _ => self.render_tex = Some(self.egui_ctx.load_texture("render", img, egui::TextureOptions::LINEAR)),
        }
    }

    // ----------------------------------------------------------------------- UI

    fn ui(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("menu").show(ui, |ui| self.menu_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        if self.show_outliner {
            egui::Panel::left("outliner").default_size(260.0).resizable(true).show(ui, |ui| self.outliner(ui));
        }
        if self.show_props {
            egui::Panel::right("props").default_size(300.0).resizable(true).show(ui, |ui| self.properties(ui));
        }
        egui::CentralPanel::no_frame().show(ui, |ui| {
            self.central = ui.max_rect();
            self.viewport_overlay(ui);
        });
        let ctx = ui.ctx().clone();
        if self.show_render {
            self.render_window(&ctx);
        }
        if self.show_help {
            egui::Window::new("Controles").open(&mut self.show_help).resizable(false).show(&ctx, |ui| {
                egui::Grid::new("help").striped(true).show(ui, |ui| {
                    for (k, v) in [
                        ("Botón central", "Orbitar"),
                        ("Shift + botón central", "Desplazar (pan)"),
                        ("Ctrl + botón central / rueda", "Zoom"),
                        ("WASD / flechas, Q/E", "Moverse por la escena (Shift = rápido)"),
                        ("Botón derecho + arrastrar", "Mirar alrededor (rueda = velocidad de vuelo)"),
                        ("Alt + clic izquierdo", "Orbitar (sin botón central)"),
                        ("Clic izquierdo", "Seleccionar objeto"),
                        ("Num1 / Num3 / Num7 (Ctrl = opuesto)", "Vista frontal / derecha / superior"),
                        ("Num5", "Perspectiva / ortográfica"),
                        ("Num0", "Cámara de la escena"),
                        ("Inicio", "Encuadrar todo"),
                        ("F / Num.", "Encuadrar selección"),
                        ("Z / Shift+Z", "Cambiar sombreado / alambre superpuesto"),
                        ("F12", "Render en el viewport (te puedes mover dentro) · Esc sale"),
                        ("Ctrl+F12 · Ctrl+S", "Render a archivo · guardar la vista renderizada"),
                        ("T / N", "Mostrar outliner / propiedades"),
                        ("Ctrl+O", "Abrir escena (.cvscene o .blend)"),
                    ] {
                        ui.strong(k);
                        ui.label(v);
                        ui.end_row();
                    }
                });
            });
        }
    }

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.menu_button("Archivo", |ui| {
                if ui.button("Abrir...  (Ctrl+O)").clicked() {
                    self.actions.push(Action::OpenDialog);
                    ui.close();
                }
                if ui.button("Guardar render...").clicked() {
                    self.actions.push(Action::SaveRender);
                    ui.close();
                }
                ui.separator();
                if ui.button("Salir").clicked() {
                    self.actions.push(Action::Quit);
                }
            });
            ui.menu_button("Vista", |ui| {
                if ui.button("Encuadrar todo  (Inicio)").clicked() {
                    self.actions.push(Action::FrameAll);
                    ui.close();
                }
                if ui.button("Encuadrar selección  (F)").clicked() {
                    self.actions.push(Action::FrameSelected);
                    ui.close();
                }
                if ui.button("Cámara de escena  (Num0)").clicked() {
                    self.actions.push(Action::SceneCamera);
                    ui.close();
                }
                ui.checkbox(&mut self.cam.ortho, "Ortográfica  (Num5)");
                ui.separator();
                ui.checkbox(&mut self.show_outliner, "Outliner  (T)");
                ui.checkbox(&mut self.show_props, "Propiedades  (N)");
                ui.checkbox(&mut self.set.show_grid, "Rejilla");
            });
            ui.menu_button("Render", |ui| {
                if ui.button("Render en el viewport  (F12)").clicked() {
                    self.actions.push(Action::ToggleRenderMode);
                    ui.close();
                }
                if ui.button("Guardar vista renderizada  (Ctrl+S)").clicked() {
                    self.actions.push(Action::SaveView);
                    ui.close();
                }
                ui.separator();
                if ui.button("Renderizar imagen a archivo  (Ctrl+F12)").clicked() {
                    self.actions.push(Action::Render);
                    ui.close();
                }
                if ui.button("Ver render").clicked() {
                    self.show_render = true;
                    ui.close();
                }
            });
            ui.menu_button("Ayuda", |ui| {
                if ui.button("Controles  (F1)").clicked() {
                    self.show_help = true;
                    ui.close();
                }
            });
            ui.separator();
            ui.label(egui::RichText::new("ClaudeView").strong().color(egui::Color32::from_rgb(230, 140, 60)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(&mut self.set.wire_overlay, "Alambre superpuesto");
                ui.separator();
                let rendering = self.set.shading == Shading::Rendered;
                if ui.selectable_label(rendering, "🎬 Render F12").clicked() {
                    self.actions.push(Action::ToggleRenderMode);
                }
                ui.separator();
                ui.selectable_value(&mut self.set.shading, Shading::Material, "Material");
                ui.selectable_value(&mut self.set.shading, Shading::Solid, "Sólido");
                ui.selectable_value(&mut self.set.shading, Shading::Wire, "Alambre");
                ui.label("Sombreado:");
            });
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(l) = &self.loader {
                ui.spinner();
                ui.label(l.status.lock().unwrap().clone());
            } else {
                ui.label(&self.status);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let s = self.viewport.stats;
                ui.label(format!("{:.0} FPS ({:.1} ms)", 1000.0 / self.frame_ms.max(0.01), self.frame_ms));
                ui.separator();
                if let Some(sc) = &self.scene {
                    ui.label(format!(
                        "Visibles {}/{} | Tris {:.2}M / {:.2}M | Draws {} | Culling {:.1} ms",
                        s.visible,
                        sc.instances.len(),
                        s.triangles as f64 / 1e6,
                        sc.total_triangles() as f64 / 1e6,
                        s.draws,
                        s.cull_ms
                    ));
                }
            });
        });
    }

    fn outliner(&mut self, ui: &mut egui::Ui) {
        ui.heading("Outliner");
        ui.horizontal(|ui| {
            ui.label("🔍");
            ui.text_edit_singleline(&mut self.filter);
        });
        ui.separator();
        let Some(s) = self.scene.clone() else {
            ui.label("Sin escena. Arrastra un .cvscene o .blend a la ventana.");
            return;
        };
        if self.filter_key.0 != self.filter || self.filter_key.1 != s.instances.len() {
            let f = self.filter.to_lowercase();
            self.filtered = (0..s.instances.len() as u32)
                .filter(|&i| f.is_empty() || s.instance_name(i as usize).to_lowercase().contains(&f))
                .collect();
            self.filter_key = (self.filter.clone(), s.instances.len());
        }
        ui.label(format!("{} objetos", self.filtered.len()));
        let row_h = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, row_h, self.filtered.len(), |ui, range| {
            for &i in &self.filtered[range] {
                let sel = self.set.selected == Some(i);
                let r = ui.selectable_label(sel, format!("• {}", s.instance_name(i as usize)));
                if r.clicked() {
                    self.actions.push(Action::Select(Some(i)));
                }
                if r.double_clicked() {
                    self.actions.push(Action::Select(Some(i)));
                    self.actions.push(Action::FrameSelected);
                }
            }
        });
    }

    fn properties(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::CollapsingHeader::new("🎬 Render (F12)").default_open(true).show(ui, |ui| self.render_props(ui));
            egui::CollapsingHeader::new("🖥 Viewport").default_open(true).show(ui, |ui| {
                ui.add(egui::Slider::new(&mut self.set.lod_error_px, 0.25..=16.0).logarithmic(true).text("Error LOD (px)"));
                ui.add(egui::Slider::new(&mut self.set.cull_px, 0.0..=8.0).text("Descartar < px"));
                ui.checkbox(&mut self.set.textures_in_solid, "Texturas en modo sólido");
                ui.add(egui::Slider::new(&mut self.cam.fov_y, 0.1..=2.5).text("FOV (rad)"));
                ui.label(format!("GPU del viewport: [{}] {}", self.ctx.info.index, self.ctx.info.name));
            });
            if let Some(s) = self.scene.clone() {
                egui::CollapsingHeader::new("📦 Objeto").default_open(true).show(ui, |ui| match self.set.selected {
                    Some(i) => {
                        let inst = &s.instances[i as usize];
                        let m = &s.meta.meshes[inst.mesh as usize];
                        ui.label(format!("Nombre: {}", s.instance_name(i as usize)));
                        ui.label(format!("Malla: {}", m.name));
                        ui.label(format!("Triángulos: {}", m.tri_count));
                        ui.label(format!(
                            "LODs: {}",
                            m.lods.iter().map(|l| (l.submeshes.iter().map(|x| x.index_count as u64).sum::<u64>() / 3).to_string()).collect::<Vec<_>>().join(" / ")
                        ));
                        ui.label(format!("Posición: {:.2}, {:.2}, {:.2}", inst.xform[3], inst.xform[7], inst.xform[11]));
                        let mats: Vec<&str> = m.lods[0]
                            .submeshes
                            .iter()
                            .filter_map(|sm| s.meta.materials.get(sm.material as usize).map(|x| x.name.as_str()))
                            .collect();
                        ui.label(format!("Materiales: {}", mats.join(", ")));
                    }
                    None => {
                        ui.label("Nada seleccionado (clic en el viewport o en el outliner)");
                    }
                });
                egui::CollapsingHeader::new("🌍 Escena").default_open(false).show(ui, |ui| {
                    ui.label(format!("Origen: {}", s.meta.source));
                    ui.label(format!("Generado por: {}", s.meta.generator));
                    ui.label(format!("Mallas: {}", s.meta.meshes.len()));
                    ui.label(format!("Instancias: {}", s.instances.len()));
                    ui.label(format!("Triángulos: {:.2} M", s.total_triangles() as f64 / 1e6));
                    ui.label(format!("Materiales: {}  Texturas: {}  Luces: {}", s.meta.materials.len(), s.meta.textures.len(), s.meta.lights.len()));
                    ui.label(format!("Cámara: {}", s.meta.camera.as_ref().map(|c| c.name.as_str()).unwrap_or("(ninguna)")));
                });
            }
        });
    }

    fn render_props(&mut self, ui: &mut egui::Ui) {
        ui.label("Dispositivos (puedes combinar Vulkan y CUDA):");
        for (i, g) in self.gpus.iter().enumerate() {
            ui.horizontal(|ui| {
                let m = &mut self.rui.dev_mode[i];
                ui.label(format!("GPU {i}"));
                ui.selectable_value(m, 0, "Off");
                ui.selectable_value(m, 1, "Vulkan");
                ui.add_enabled_ui(self.cuda_gpus > i, |ui| {
                    ui.selectable_value(m, 2, "CUDA");
                });
            });
            ui.label(egui::RichText::new(format!("   {} ({:.0} GB)", g.name, g.vram as f64 / 1073741824.0)).small().weak());
        }
        ui.horizontal(|ui| {
            if ui.button("Todas Vulkan").clicked() {
                self.rui.dev_mode.iter_mut().for_each(|m| *m = 1);
            }
            if ui.add_enabled(self.cuda_gpus > 0, egui::Button::new("Todas CUDA")).clicked() {
                let n = self.cuda_gpus;
                self.rui.dev_mode.iter_mut().enumerate().for_each(|(i, m)| *m = if i < n { 2 } else { 1 });
            }
        });
        ui.separator();
        egui::Grid::new("rs").num_columns(2).show(ui, |ui| {
            ui.label("Muestras");
            ui.add(egui::DragValue::new(&mut self.rui.spp).range(1..=65536));
            ui.end_row();
            ui.label("Rebotes");
            ui.add(egui::DragValue::new(&mut self.rui.bounces).range(1..=64));
            ui.end_row();
            ui.label("Resolución");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.rui.width).range(16..=16384));
                ui.label("x");
                ui.add(egui::DragValue::new(&mut self.rui.height).range(16..=16384));
            });
            ui.end_row();
            ui.label("Escala %");
            ui.add(egui::Slider::new(&mut self.rui.percent, 5..=200));
            ui.end_row();
            ui.label("Clamp indirecto");
            ui.add(egui::DragValue::new(&mut self.rui.clamp).range(0.1..=1000.0).speed(0.1));
            ui.end_row();
            ui.label("Exposición");
            ui.add(egui::DragValue::new(&mut self.rui.exposure).range(-10.0..=10.0).speed(0.05));
            ui.end_row();
            ui.label("Transformada");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.rui.agx, true, "AgX");
                ui.selectable_value(&mut self.rui.agx, false, "Standard");
            });
            ui.end_row();
        });
        egui::Grid::new("rs2").num_columns(2).show(ui, |ui| {
            ui.label("Contraste (look)");
            ui.add(egui::DragValue::new(&mut self.rui.contrast).range(0.3..=2.5).speed(0.01));
            ui.end_row();
            ui.label("Resolución viewport %");
            ui.add(egui::Slider::new(&mut self.rui.live_scale, 10..=100));
            ui.end_row();
            ui.label("% al moverse");
            ui.add(egui::Slider::new(&mut self.rui.live_move_scale, 5..=100));
            ui.end_row();
        });
        ui.checkbox(&mut self.rui.denoise, "Denoiser (quita la 'nieve' del ruido)");
        let has_cam = self.scene.as_ref().map(|s| s.meta.camera.is_some()).unwrap_or(false);
        ui.add_enabled(has_cam, egui::Checkbox::new(&mut self.rui.scene_camera, "Usar cámara de la escena (si no, la vista actual)"));
        ui.horizontal(|ui| {
            let running = self.job.as_ref().map(|j| !j.progress.done()).unwrap_or(false);
            let label = if self.set.shading == Shading::Rendered { "■ Salir del render (Esc)" } else { "▶ Render F12 (en el viewport)" };
            if ui.add_enabled(self.scene.is_some(), egui::Button::new(label)).clicked() {
                self.actions.push(Action::ToggleRenderMode);
            }
            if ui.add_enabled(self.scene.is_some(), egui::Button::new("Imagen a archivo (Ctrl+F12)")).clicked() {
                self.actions.push(Action::Render);
            }
            if running && ui.button("■ Cancelar").clicked() {
                self.actions.push(Action::CancelRender);
            }
        });
    }

    fn render_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_render;
        let mut save = false;
        let mut cancel = false;
        egui::Window::new("Render").open(&mut open).default_size([820.0, 560.0]).resizable(true).show(ctx, |ui| {
            let Some(j) = &self.job else {
                ui.label("Aún no hay render. Pulsa F12.");
                return;
            };
            let p = &j.progress;
            let done = p.done();
            ui.horizontal(|ui| {
                ui.add(egui::ProgressBar::new(p.fraction()).show_percentage().desired_width(260.0));
                ui.label(format!(
                    "{:.1}s  tiles {}/{}",
                    p.elapsed(),
                    p.tiles_done.load(std::sync::atomic::Ordering::Relaxed),
                    p.tiles_total
                ));
                if !done && ui.button("Cancelar").clicked() {
                    cancel = true;
                }
                if ui.button("Guardar...").clicked() {
                    save = true;
                }
            });
            ui.label(
                egui::RichText::new(format!(
                    "{}x{} · {} spp · {}",
                    j.cfg.width,
                    j.cfg.height,
                    j.cfg.spp,
                    j.cfg.devices.iter().map(|d| format!("{} GPU {}", d.backend.name(), d.gpu)).collect::<Vec<_>>().join(" + ")
                ))
                .small(),
            );
            for l in p.device_log.lock().unwrap().iter() {
                ui.label(egui::RichText::new(l).small().weak());
            }
            for e in p.errors.lock().unwrap().iter() {
                ui.colored_label(egui::Color32::LIGHT_RED, e);
            }
            if let Some(t) = &self.render_tex {
                let avail = ui.available_size();
                let ts = t.size_vec2();
                let k = (avail.x / ts.x).min(avail.y / ts.y).min(1.0).max(0.05);
                ui.centered_and_justified(|ui| {
                    ui.add(egui::Image::new((t.id(), ts * k)));
                });
            }
        });
        if save {
            self.actions.push(Action::SaveRender);
        }
        if cancel {
            self.actions.push(Action::CancelRender);
        }
        self.show_render = open;
    }

    fn viewport_overlay(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        let painter = ui.painter_at(rect);
        if self.set.shading == Shading::Rendered {
            if let Some(t) = &self.live_tex {
                let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                painter.image(t.id(), rect, uv, egui::Color32::WHITE);
            }
            let info = match &self.live {
                Some(l) => {
                    use std::sync::atomic::Ordering::Relaxed;
                    let errs = l.shared.errors.lock().unwrap().clone();
                    if !errs.is_empty() {
                        format!("Error: {}", errs.join(" | "))
                    } else if l.shared.ready.load(Relaxed) == 0 {
                        "Preparando las GPUs para el render en tiempo real (subiendo la escena)...".to_string()
                    } else if l.shared.pause.load(Relaxed) {
                        "Render en tiempo real en pausa mientras se hace el render F12".to_string()
                    } else {
                        let f = l.shared.film.lock().unwrap();
                        format!(
                            "Render F12 · {:.0} / {} muestras{} · {}x{} · {:.1}s · {}   ·   muévete con WASD/ratón · Esc salir · Ctrl+S guardar",
                            f.avg_samples(),
                            self.rui.spp,
                            if self.rui.denoise { " · denoiser" } else { "" },
                            f.w,
                            f.h,
                            f.started.elapsed().as_secs_f32(),
                            l.devices.iter().map(|d| format!("{} {}", d.backend.name(), d.gpu)).collect::<Vec<_>>().join(" + ")
                        )
                    }
                }
                None if self.scene.is_none() => String::new(),
                None => "Selecciona al menos una GPU en Propiedades > Render".to_string(),
            };
            painter.text(rect.left_bottom() + egui::vec2(12.0, -12.0), egui::Align2::LEFT_BOTTOM, info, egui::FontId::proportional(13.0), egui::Color32::from_gray(235));
        }
        let txt = egui::Color32::from_gray(220);
        let font = egui::FontId::proportional(13.0);
        let mode = if self.cam.ortho { "Ortográfica de usuario" } else { "Perspectiva de usuario" };
        painter.text(rect.left_top() + egui::vec2(12.0, 10.0), egui::Align2::LEFT_TOP, mode, font.clone(), txt);
        if let Some(i) = self.set.selected {
            if let Some(s) = &self.scene {
                painter.text(
                    rect.left_top() + egui::vec2(12.0, 28.0),
                    egui::Align2::LEFT_TOP,
                    format!("({}) {}", i, s.instance_name(i as usize)),
                    font.clone(),
                    egui::Color32::from_rgb(255, 170, 60),
                );
            }
        }
        if self.scene.is_none() && self.loader.is_none() {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Arrastra aquí un archivo .cvscene o .blend  ·  Ctrl+O para abrir",
                egui::FontId::proportional(18.0),
                egui::Color32::from_gray(150),
            );
        }
        // Navigation gizmo (click an axis to snap the view), Blender style.
        let c = rect.right_top() + egui::vec2(-70.0, 70.0);
        let r = 48.0;
        painter.circle_filled(c, r + 10.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 12));
        let view = self.cam.view();
        let axes = [
            (Vec3::X, egui::Color32::from_rgb(230, 60, 80), "X", (0.0, 0.0), (180.0, 0.0)),
            (Vec3::Y, egui::Color32::from_rgb(130, 200, 40), "Y", (90.0, 0.0), (-90.0, 0.0)),
            (Vec3::Z, egui::Color32::from_rgb(60, 130, 240), "Z", (-90.0, 90.0), (-90.0, -90.0)),
        ];
        let mut items: Vec<(f32, egui::Pos2, egui::Color32, &str, bool, (f32, f32))> = Vec::new();
        for (a, col, name, pos_view, neg_view) in axes {
            let v = view.transform_vector3(a);
            let p = c + egui::vec2(v.x, -v.y) * r;
            let n = c - egui::vec2(v.x, -v.y) * r;
            items.push((v.z, p, col, name, true, pos_view));
            items.push((-v.z, n, col, name, false, neg_view));
        }
        items.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, p, col, name, pos, target) in items {
            if pos {
                painter.line_segment([c, p], egui::Stroke::new(2.0, col));
                painter.circle_filled(p, 9.0, col);
                painter.text(p, egui::Align2::CENTER_CENTER, name, egui::FontId::proportional(11.0), egui::Color32::BLACK);
            } else {
                painter.circle(p, 7.0, col.gamma_multiply(0.35), egui::Stroke::new(1.5, col));
            }
            let resp = ui.interact(egui::Rect::from_center_size(p, egui::vec2(18.0, 18.0)), ui.id().with((name, pos)), egui::Sense::click());
            if resp.clicked() {
                self.cam.set_axis_view(target.0, target.1);
            }
        }
    }
}

/// Set CV_DEBUG=1 to trace the frame loop on stderr.
fn trace(s: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("CV_DEBUG").is_some()) {
        eprintln!("[trace] {s}");
    }
}

fn is_srgb(f: vk::Format) -> bool {
    matches!(f, vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB)
}

fn setup_style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = egui::Color32::from_rgb(48, 48, 48);
    v.window_fill = egui::Color32::from_rgb(40, 40, 40);
    v.extreme_bg_color = egui::Color32::from_rgb(30, 30, 30);
    v.selection.bg_fill = egui::Color32::from_rgb(71, 114, 179);
    v.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(48, 48, 48);
    v.widgets.inactive.bg_fill = egui::Color32::from_rgb(84, 84, 84);
    v.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(70, 70, 70);
    v.widgets.hovered.bg_fill = egui::Color32::from_rgb(100, 100, 100);
    v.widgets.active.bg_fill = egui::Color32::from_rgb(71, 114, 179);
    v.window_corner_radius = egui::CornerRadius::same(6);
    ctx.set_visuals(v);
}
