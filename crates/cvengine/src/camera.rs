//! Blender-style orbit / fly camera (Z up).

use crate::pt::CameraDesc;
use glam::{Mat4, Vec3};

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub dist: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
    pub ortho: bool,
    pub near: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        OrbitCamera {
            target: Vec3::ZERO,
            dist: 10.0,
            yaw: (-60f32).to_radians(),
            pitch: 25f32.to_radians(),
            fov_y: 50f32.to_radians(),
            ortho: false,
            near: 0.05,
        }
    }
}

const PITCH_LIMIT: f32 = 1.5705;

impl OrbitCamera {
    /// Unit vector from target to eye.
    pub fn dir(&self) -> Vec3 {
        Vec3::new(self.pitch.cos() * self.yaw.cos(), self.pitch.cos() * self.yaw.sin(), self.pitch.sin())
    }
    pub fn eye(&self) -> Vec3 {
        self.target + self.dir() * self.dist
    }
    pub fn forward(&self) -> Vec3 {
        -self.dir()
    }
    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Z).normalize_or(Vec3::X)
    }
    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize()
    }
    pub fn view(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), self.target, Vec3::Z)
    }
    pub fn half_height(&self) -> f32 {
        self.dist * (self.fov_y * 0.5).tan()
    }
    /// Reversed-Z projection (infinite far plane for perspective).
    pub fn proj(&self, aspect: f32) -> Mat4 {
        if self.ortho {
            let h = self.half_height();
            let depth = self.dist * 100.0 + 1e4;
            Mat4::orthographic_rh(-h * aspect, h * aspect, -h, h, depth, -depth)
        } else {
            let near = (self.dist * 0.001).clamp(0.001, self.near.max(0.001));
            Mat4::perspective_infinite_reverse_rh(self.fov_y, aspect, near)
        }
    }
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj(aspect) * self.view()
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.006;
        self.pitch = (self.pitch + dy * 0.006).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }
    /// First-person look: rotate around the eye.
    pub fn look(&mut self, dx: f32, dy: f32) {
        let eye = self.eye();
        self.yaw -= dx * 0.004;
        self.pitch = (self.pitch + dy * 0.004).clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.target = eye - self.dir() * self.dist;
    }
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_h: f32) {
        let s = 2.0 * self.half_height() / viewport_h.max(1.0);
        self.target += (-self.right() * dx + self.up() * dy) * s;
    }
    pub fn zoom(&mut self, factor: f32) {
        self.dist = (self.dist * factor).clamp(1e-3, 1e7);
    }
    pub fn fly(&mut self, local: Vec3, amount: f32) {
        let mv = self.right() * local.x + self.forward() * local.y + Vec3::Z * local.z;
        self.target += mv * amount;
    }
    pub fn set_axis_view(&mut self, yaw_deg: f32, pitch_deg: f32) {
        self.yaw = yaw_deg.to_radians();
        self.pitch = pitch_deg.to_radians().clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }
    pub fn frame(&mut self, mn: Vec3, mx: Vec3) {
        let c = (mn + mx) * 0.5;
        let r = ((mx - mn).length() * 0.5).max(0.01);
        self.target = c;
        self.dist = r / (self.fov_y * 0.5).sin() * 1.05;
    }
    /// Look through a Blender camera.
    pub fn set_from_scene(&mut self, c: &cvformat::Camera, _aspect: f32) {
        let d = CameraDesc::from_scene(c);
        let dir = -d.fwd;
        self.pitch = dir.z.clamp(-1.0, 1.0).asin().clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.yaw = dir.y.atan2(dir.x);
        self.dist = self.dist.clamp(1.0, 50.0);
        self.target = d.pos + d.fwd * self.dist;
        if c.fov_y > 0.0 {
            self.fov_y = c.fov_y;
        }
        self.ortho = c.ortho;
    }
    /// Camera description for the path tracer (current viewport view).
    pub fn desc(&self, aspect: f32) -> CameraDesc {
        CameraDesc {
            pos: self.eye(),
            fwd: self.forward(),
            right: self.right(),
            up: self.up(),
            fov_y: self.fov_y,
            ortho_scale: if self.ortho { self.half_height() * 2.0 * aspect.max(1.0) } else { 0.0 },
        }
    }
}
