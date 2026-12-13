# Vendored crates

Patched copies of upstream crates, wired in through `[patch.crates-io]` in the root
`Cargo.toml`. Both are the exact crates.io tarballs plus the diff below.

- `jxl-oxide` 0.12.6
- `jxl-render` 0.12.4

## Why

JPEG XL decoders add synthetic photon noise after upsampling, at full resolution, when the file
asks for it. That noise hides the resampling signature this tool looks for, and upstream has no
switch to turn it off. The patch adds `JxlImageBuilder::render_noise(bool)` and
`JxlImage::{render_noise, set_render_noise}` (default `true`, so behavior is unchanged unless
asked), mirroring `set_render_spot_color`.

Drop these copies and the `[patch.crates-io]` section once upstream ships a switch for noise rendering.

## Diff against the published crates

```diff
diff a/jxl-oxide/src/lib.rs b/jxl-oxide/src/lib.rs
--- a/jxl-oxide/src/lib.rs
+++ b/jxl-oxide/src/lib.rs
@@ -200,6 +200,7 @@
     pool: Option<JxlThreadPool>,
     tracker: Option<AllocTracker>,
     force_wide_buffers: bool,
+    skip_noise: bool,
 }
 
 impl JxlImageBuilder {
@@ -221,6 +222,12 @@
         self
     }
 
+    /// Sets whether synthetic photon noise is added when rendering. Defaults to `true`.
+    pub fn render_noise(mut self, render_noise: bool) -> Self {
+        self.skip_noise = !render_noise;
+        self
+    }
+
     /// Consumes the builder, and creates an empty, uninitialized JPEG XL image decoder.
     pub fn build_uninit(self) -> UninitializedJxlImage {
         UninitializedJxlImage {
@@ -230,6 +237,7 @@
             buffer: Vec::new(),
             aux_boxes: AuxBoxList::new(),
             force_wide_buffers: self.force_wide_buffers,
+            skip_noise: self.skip_noise,
         }
     }
 
@@ -316,6 +324,7 @@
     buffer: Vec<u8>,
     aux_boxes: AuxBoxList,
     force_wide_buffers: bool,
+    skip_noise: bool,
 }
 
 impl UninitializedJxlImage {
@@ -425,6 +434,7 @@
         builder = builder.force_wide_buffers(self.force_wide_buffers);
         #[cfg_attr(not(any(feature = "lcms2", feature = "moxcms")), allow(unused_mut))]
         let mut ctx = builder.build(image_header.clone())?;
+        ctx.set_render_noise(!self.skip_noise);
         #[cfg(feature = "lcms2")]
         ctx.set_cms(Lcms2);
         #[cfg(all(not(feature = "lcms2"), feature = "moxcms"))]
@@ -611,6 +621,22 @@
         self
     }
 
+    /// Returns whether synthetic photon noise will be added when rendering.
+    #[inline]
+    pub fn render_noise(&self) -> bool {
+        self.ctx.render_noise()
+    }
+
+    /// Sets whether synthetic photon noise will be added when rendering.
+    ///
+    /// Frames that a multithreaded pool already rendered ahead keep their result; use
+    /// [`JxlImageBuilder::render_noise`] to disable noise before any frame is loaded.
+    #[inline]
+    pub fn set_render_noise(&mut self, render_noise: bool) -> &mut Self {
+        self.ctx.set_render_noise(render_noise);
+        self
+    }
+
     /// Returns the list of auxiliary boxes in the JPEG XL container.
     ///
     /// The list may contain Exif and XMP metadata.
diff a/jxl-render/src/lib.rs b/jxl-render/src/lib.rs
--- a/jxl-render/src/lib.rs
+++ b/jxl-render/src/lib.rs
@@ -1,4 +1,5 @@
 //! This crate is the core of jxl-oxide that provides JPEG XL renderer.
+use std::sync::atomic::{AtomicBool, Ordering};
 use std::sync::{Arc, Mutex};
 
 use jxl_bitstream::Bitstream;
@@ -55,6 +56,7 @@
     cms: Box<dyn ColorManagementSystem + Send + Sync>,
     cached_transform: Mutex<Option<ColorTransform>>,
     force_wide_buffers: bool,
+    render_noise: Arc<AtomicBool>,
 }
 
 impl std::fmt::Debug for RenderContext {
@@ -184,6 +186,7 @@
             cms: Box::new(jxl_color::NullCms),
             cached_transform: Mutex::new(None),
             force_wide_buffers: self.force_wide_buffers,
+            render_noise: Arc::new(AtomicBool::new(true)),
         })
     }
 }
@@ -196,6 +199,21 @@
 }
 
 impl RenderContext {
+    /// Returns whether synthetic photon noise is added when rendering. Defaults to `true`.
+    #[inline]
+    pub fn render_noise(&self) -> bool {
+        self.render_noise.load(Ordering::Relaxed)
+    }
+
+    /// Sets whether synthetic photon noise is added when rendering.
+    ///
+    /// Frames that were already rendered keep their result, so set this before loading frames
+    /// if a multithreaded pool may start rendering eagerly.
+    #[inline]
+    pub fn set_render_noise(&self, render_noise: bool) {
+        self.render_noise.store(render_noise, Ordering::Relaxed);
+    }
+
     #[inline]
     pub fn set_cms(&mut self, cms: impl ColorManagementSystem + Send + Sync + 'static) {
         *self.cached_transform.get_mut().unwrap() = None;
@@ -491,6 +509,7 @@
         mut state: FrameRender<S>,
         image_region: Region,
         prev_frame_visibility: (usize, usize),
+        render_noise: bool,
         pool: &JxlThreadPool,
     ) -> FrameRender<S> {
         if let Some(lf) = &reference_frames.lf {
@@ -526,6 +545,7 @@
             image_region,
             pool.clone(),
             prev_frame_visibility,
+            render_noise,
         );
         match result {
             Ok(grid) => FrameRender::Done(grid),
@@ -548,6 +568,7 @@
         let prev_frame_visibility = self.get_previous_frames_visibility(&frame);
 
         let pool = self.pool.clone();
+        let render_noise = Arc::clone(&self.render_noise);
         Arc::new(move |state, image_region| {
             Self::do_render(
                 &frame,
@@ -555,6 +576,7 @@
                 state,
                 image_region,
                 prev_frame_visibility,
+                render_noise.load(Ordering::Relaxed),
                 &pool,
             )
         })
@@ -781,6 +803,7 @@
                 state,
                 image_region,
                 prev_frame_visibility,
+                self.render_noise(),
                 &self.pool,
             );
 
@@ -843,6 +866,7 @@
                 state,
                 image_region,
                 prev_frame_visibility,
+                self.render_noise(),
                 &self.pool,
             );
 
diff a/jxl-render/src/render.rs b/jxl-render/src/render.rs
--- a/jxl-render/src/render.rs
+++ b/jxl-render/src/render.rs
@@ -18,6 +18,7 @@
     image_region: Region,
     pool: JxlThreadPool,
     frame_visibility: (usize, usize),
+    render_noise: bool,
 ) -> Result<ImageWithRegion> {
     let frame_region = util::image_region_to_frame(frame, image_region, false);
     tracing::debug!(
@@ -143,6 +144,7 @@
         cache,
         frame_visibility.0,
         frame_visibility.1,
+        render_noise,
         &pool,
     )?;
 
@@ -164,6 +166,7 @@
     cache: &mut RenderCache<S>,
     visible_frames_num: usize,
     invisible_frames_num: usize,
+    render_noise: bool,
     pool: &JxlThreadPool,
 ) -> Result<()> {
     let image_header = frame.image_header();
@@ -204,7 +207,7 @@
         }
     }
 
-    if let Some(noise) = &lf_global.noise {
+    if let Some(noise) = lf_global.noise.as_ref().filter(|_| render_noise) {
         if grid.color_channels() == 3 {
             grid.convert_modular_color(image_header.metadata.bit_depth)?;
             features::render_noise(
```
