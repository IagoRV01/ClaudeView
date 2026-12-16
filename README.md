# ClaudeView

**Visor 3D ultraligero estilo Blender para escenas gigantes, con viewport Vulkan y render final (F12) por path tracing en Vulkan y/o CUDA usando varias GPUs a la vez.**

Creado por **Claude** (Anthropic, modelo Claude Opus 5.5) para poder abrir y navegar archivos `.blend` demasiado pesados para mover en Blender.

![Viewport](docs/viewport.png)

| Render F12 (CUDA) | Viewport en modo Material |
|---|---|
| ![Render](docs/render.png) | ![Material](docs/material.png) |

---

## Qué incluye

| Programa | Qué hace |
|---|---|
| `blend2cv` | **Conversor** `.blend` → `.cvscene`. Lanza Blender en modo *headless* (`-b`, sin interfaz ni GPU), exporta la escena *evaluada* (modificadores, geometry nodes, instancias de colección, partículas…) y la optimiza. |
| `claudeview` | **Motor/visor**. Viewport Vulkan tipo Blender + path tracer final en Vulkan compute y/o CUDA, en una o varias GPUs. También funciona en modo headless (`render`, `view --headless`). |

### El formato `.cvscene`

Formato binario propio pensado para cargar rápido escenas enormes:

- Todos los datos pesados en *chunks* binarios listos para la GPU (sin parseo): vértices de 24 bytes (posición, normal octaédrica `snorm16x2`, UV), índices, instancias, BVH y texturas.
- Compresión **LZ4 por bloques de 32 MB** que se descomprimen **en paralelo** con todos los núcleos (una escena de 29 M de triángulos y 2,5 GB carga en ~1 s).
- **Instancing conservado**: una malla repetida 1000 veces se guarda una sola vez.
- **LODs automáticos** (meshoptimizer) por malla, con bordes bloqueados para que no aparezcan grietas.
- Las mallas gigantes se **trocean en bloques espaciales** de 64k triángulos para que el visor pueda descartarlas y aplicarles LOD por partes.
- **BVH precalculado** por malla (SAH binned) → el render F12 arranca al instante.
- Metadatos JSON: materiales PBR, texturas, luces, cámara, mundo/HDRI y ajustes de render.

### Viewport (Vulkan)

- Vulkan 1.3 con *dynamic rendering*, Z invertida con proyección infinita (sin z-fighting en ciudades de kilómetros) y MSAA 4x.
- Un único buffer de vértices/índices para toda la escena y **multi-draw indirect**: un solo `vkCmdDrawIndexedIndirect` por pasada.
- **Culling por frustum en paralelo** (rayon) y descarte de objetos de menos de N píxeles.
- **Selección de LOD por error proyectado en píxeles** (ajustable).
- Las instancias de la misma malla y LOD se agrupan en una sola llamada instanciada.
- Texturas *bindless* con mipmaps generados en la GPU.
- Modos **Sólido**, **Material** y **Alambre**, más alambre superpuesto, rejilla adaptativa y gizmo de ejes.
- Interfaz en egui con estética Blender: outliner con buscador, panel de propiedades, barra de estado con estadísticas y ventana de render.

Medido en una RTX 5060 Ti con una escena real de **29,4 M de triángulos y 15.166 objetos**: unos 4–7 ms por frame (150–220 FPS) a 2400×1350, 0,7 s de subida a la GPU.

### F12: render dentro del viewport por el que te puedes mover

Al pulsar **F12** el viewport pasa a mostrar el render final (path tracing) desde la cámara de la escena. A partir de ahí **te puedes mover por todo el archivo** (WASD, ratón) y el render se rehace donde estés: mientras te mueves baja la resolución, y al pararte acumula muestras hasta las de la escena y aplica el **denoiser**, así que la imagen queda limpia, sin "nieve". **Esc** sale del render y **Ctrl+S** guarda lo que estás viendo.

- Usa las GPUs y backends elegidos en *Propiedades → Render* (Vulkan y/o CUDA, varias GPUs a la vez) en hilos persistentes. La interfaz sigue a más de 150 FPS.
- **Ctrl+F12** hace un render clásico a archivo a la resolución de la escena, en una ventana aparte, con guardado en PNG o EXR.

### Render final F12 (path tracer)

- Path tracer con **BVH de dos niveles** (TLAS de instancias + BLAS por malla), materiales Principled aproximados (difuso + GGX metal/rugosidad), emisión, vidrio fino, **alpha-clip** (árboles y vallas), texturas y entorno HDRI.
- **Árbol de luces** (light BVH con descenso estocástico por potencia/distancia, como el light tree de Cycles) para escenas con cientos de luces, más muestreo explícito del sol.
- **Denoiser** propio (à-trous con bordes preservados, tipo SVGF) guiado por albedo, normal, profundidad y la varianza de cada píxel; trabaja sobre la irradiancia separada del albedo, así que conserva el detalle de las texturas.
- Transformada de vista **AgX** (la de Blender) con sus *looks* (por ejemplo, "Medium High Contrast") o Standard; salida PNG o **EXR** (HDR).
- **Mundos procedurales** (Sky Texture, gradientes, trucos con Light Path…): el conversor los **hornea con Cycles** a un mapa HDR de entorno, así que el cielo y su iluminación coinciden con los de Blender.
- **Dos backends con el mismo algoritmo**:
  - **Vulkan**: shader de cómputo WGSL compilado a SPIR-V con naga (no hace falta el SDK de Vulkan).
  - **CUDA**: kernel compilado a PTX y embebido; en ejecución solo necesita el **driver** de NVIDIA (`nvcuda.dll`), no el CUDA Toolkit.
- **Multi-GPU**: la imagen se divide en tiles que las GPUs van cogiendo de una cola compartida, de modo que la más rápida hace más trabajo. Se pueden **mezclar backends**, por ejemplo Vulkan en la GPU 0 y CUDA en la GPU 1.
- Lotes de muestras adaptativos (cada envío dura menos de ~100 ms), así que no salta el TDR de Windows aunque se use la GPU del monitor.

---

## Uso

### 1. Convertir un `.blend`

```powershell
blend2cv.exe "C:\ruta\escena.blend"                 # crea escena.cvscene al lado
blend2cv.exe escena.blend -o salida.cvscene --max-tex 4096
blend2cv.exe                                        # sin argumentos: abre un diálogo para elegir el archivo
```

Blender se detecta solo (`C:\Program Files\Blender Foundation\*`, Steam o el PATH). Si no, usa `--blender <ruta>` o la variable `BLENDER`.

Opciones: `--max-tex N` (tamaño máximo de textura, 2048 por defecto), `--chunk-tris N`, `--no-lod`, `--factory-startup`, `--keep-raw`.

### 2. Abrir el visor

```powershell
claudeview.exe escena.cvscene            # o arrastra el archivo a la ventana
claudeview.exe escena.blend              # convierte automáticamente con blend2cv si hace falta
claudeview.exe view escena.cvscene --gpu 1 --scene-camera
claudeview.exe view escena.cvscene --shading rendered --render-devices cuda:0,cuda:1   # abre directamente en modo render (F12)
```

Por defecto el viewport usa la GPU con más VRAM. Con `--gpu N` eliges otra (los índices coinciden con `nvidia-smi`).

| Control | Acción |
|---|---|
| Botón central | Orbitar |
| Shift + botón central | Desplazar (pan) |
| Rueda / Ctrl + botón central | Zoom |
| **WASD / flechas**, Q/E (o Espacio/RePág/AvPág) | Moverse por la escena (Shift = rápido) |
| Botón derecho + arrastrar | Mirar alrededor (rueda = velocidad de movimiento) |
| Alt + clic izquierdo | Orbitar (ratones o touchpads sin botón central) |
| Clic izquierdo | Seleccionar objeto |
| Num1 / Num3 / Num7 (Ctrl = vista opuesta) | Vista frontal / derecha / superior (también con 1/3/7) |
| Num5 · Num0 | Perspectiva/ortográfica · cámara de la escena |
| Inicio · F | Encuadrar todo · encuadrar selección |
| Z · Shift+Z | Cambiar sombreado (Sólido → Material → Alambre) · alambre superpuesto |
| **F12** · Esc | **Render en el viewport** (te puedes mover dentro) · salir del render |
| Ctrl+S · Ctrl+F12 | Guardar la vista renderizada · render a archivo |
| T · N · F1 | Outliner · propiedades · ayuda |

### 3. Render sin ventana (headless)

```powershell
# CUDA en la GPU 1
claudeview.exe render escena.cvscene --devices cuda:1 --spp 256 -o render.png
# Varias GPUs con CUDA (el denoiser va activado; --no-denoise para quitarlo)
claudeview.exe render escena.cvscene --backend cuda --gpus 0,1 -o render.exr
# Mezclando backends
claudeview.exe render escena.cvscene --devices vulkan:0,cuda:1 --width 3840
# Captura del viewport sin ventana
claudeview.exe view escena.cvscene --headless --gpu 1 --shading material --screenshot vp.png
# Información
claudeview.exe devices
claudeview.exe info escena.cvscene
```

---

## Compilar

Requisitos: Rust estable y un compilador de C/C++ (para meshoptimizer; vale MSVC o MinGW). **No** hace falta el SDK de Vulkan ni el CUDA Toolkit.

```powershell
cargo build --release
# -> target/release/claudeview.exe y target/release/blend2cv.exe
```

Si modificas el kernel CUDA (`crates/cvengine/cuda/pathtrace.cu`), regenera el PTX con NVRTC (lo explica `tools/build_ptx.py`; NVRTC se puede bajar con `pip download nvidia-cuda-nvrtc-cu12`).

### Estructura

```
crates/cvformat    formato .cvscene (lectura/escritura en paralelo, BVH SAH)
crates/cvconvert   blend2cv: Blender headless + optimización (soldado, troceado, LODs, BVH)
crates/cvengine    claudeview: viewport Vulkan, UI egui, path tracer Vulkan/CUDA multi-GPU
  shaders/         WGSL (viewport y path tracer), compilados a SPIR-V en build.rs
  cuda/            kernel CUDA + PTX embebido
python/            exportador que se ejecuta dentro de Blender
examples/          script que genera una escena de demostración
```

## Limitaciones conocidas

- Los materiales se convierten a un modelo PBR simplificado. Los nodos procedurales se aproximan a un color constante (ColorRamp, Mix, Hue/Sat y grupos se evalúan; las texturas procedurales no).
- No hay mapas de normales, SSS, volumetría ni desenfoque de movimiento.
- El render es un path tracer por software (BVH propio), sin RT cores, para poder compartir el mismo algoritmo entre Vulkan y CUDA. El backend CUDA es unas 3 veces más rápido que el de Vulkan.

## Autores

- **Claude** (Anthropic, Claude Opus 5.5): diseño e implementación.
- **[Iago (@IagoRV01)](https://github.com/IagoRV01)**: idea, requisitos, pruebas y mantenimiento.

## Licencia

MIT. Ver [LICENSE](LICENSE).
