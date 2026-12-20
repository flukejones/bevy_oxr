use std::{any::Any, ffi::c_void, ptr};

use bevy_math::UVec2;
use bevy_platform::future::block_on;
use bevy_render::settings::WgpuSettings;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLPixelFormat, MTLResource, MTLTexture, MTLTextureType};
use openxr::sys::Handle as _;
use openxr::{self, metal::SessionCreateInfo as MetalSessionCreateInfo, sys};
use wgpu::{Backends, DeviceDescriptor, ExperimentalFeatures, TextureFormat};
use wgpu_hal::{CopyExtent, DropCallback, api::Metal, metal::Device as MetalDevice};

use super::{
    GraphicsExt, GraphicsType, GraphicsWrap, OxrManualGraphicsConfig, device_features_and_limits,
};
use crate::{
    error::OxrError,
    session::OxrSessionCreateNextChain,
    types::{AppInfo, OxrExtensions, Result, WgpuGraphics},
};

// SAFETY: Every imported image retains its native swapchain owner. The selected wgpu
// adapter is the device required by OpenXR, and session creation retains that exact queue.
unsafe impl GraphicsExt for openxr::Metal {
    fn wrap<T: GraphicsType>(item: T::Inner<Self>) -> GraphicsWrap<T> {
        GraphicsWrap::Metal(item)
    }

    fn required_exts() -> OxrExtensions {
        let mut extensions = openxr::ExtensionSet::default();
        extensions.khr_metal_enable = true;
        extensions.into()
    }

    fn from_wgpu_format(format: TextureFormat) -> Option<u64> {
        Some(
            match format {
                TextureFormat::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
                TextureFormat::Rgba8UnormSrgb => MTLPixelFormat::RGBA8Unorm_sRGB,
                TextureFormat::Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
                TextureFormat::Bgra8UnormSrgb => MTLPixelFormat::BGRA8Unorm_sRGB,
                TextureFormat::Rgba16Float => MTLPixelFormat::RGBA16Float,
                TextureFormat::Rgb10a2Unorm => MTLPixelFormat::RGB10A2Unorm,
                TextureFormat::Rg11b10Ufloat => MTLPixelFormat::RG11B10Float,
                _ => return None,
            }
            .0 as u64,
        )
    }

    fn into_wgpu_format(format: u64) -> Option<TextureFormat> {
        [
            TextureFormat::Rgba8Unorm,
            TextureFormat::Rgba8UnormSrgb,
            TextureFormat::Bgra8Unorm,
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Rgba16Float,
            TextureFormat::Rgb10a2Unorm,
            TextureFormat::Rg11b10Ufloat,
        ]
        .into_iter()
        .find(|candidate| Self::from_wgpu_format(*candidate) == Some(format))
    }

    unsafe fn to_wgpu_img(
        image: *mut c_void,
        device: &wgpu::Device,
        format: TextureFormat,
        resolution: UVec2,
        owner: DropCallback,
    ) -> Result<wgpu::Texture> {
        // SAFETY: GraphicsExt requires a live runtime-provided MTLTexture pointer.
        // Retain it independently of the runtime's own reference.
        let raw = unsafe { Retained::<ProtocolObject<dyn MTLTexture>>::retain(image.cast()) }
            .ok_or(OxrError::InvalidMetalImage("null texture"))?;
        if raw.width() != resolution.x as usize
            || raw.height() != resolution.y as usize
            || raw.arrayLength() != 2
            || raw.mipmapLevelCount() != 1
            || raw.sampleCount() != 1
            || raw.textureType() != MTLTextureType::Type2DArray
        {
            return Err(OxrError::InvalidMetalImage(
                "expected a single-sample, single-mip stereo 2D array with the negotiated extent",
            ));
        }
        if Some(raw.pixelFormat().0 as u64) != Self::from_wgpu_format(format) {
            return Err(OxrError::InvalidMetalImage(
                "pixel format differs from the negotiated swapchain format",
            ));
        }
        // SAFETY: This read-only HAL guard is scoped to the live wgpu device.
        let native_device =
            unsafe { device.as_hal::<Metal>() }.ok_or(OxrError::NoAvailableBackend)?;
        if ptr::from_ref(&*raw.device()).cast::<c_void>()
            != ptr::from_ref(&**native_device.raw_device()).cast::<c_void>()
        {
            return Err(OxrError::InvalidMetalImage(
                "texture and wgpu device differ",
            ));
        }
        // SAFETY: Native texture type, extent, format and device were checked above.
        // OpenXR created COLOR_ATTACHMENT|SAMPLED storage. The drop callback retains
        // its swapchain through HAL/view/in-flight references, without taking runtime ownership.
        let texture = unsafe {
            MetalDevice::texture_from_raw(
                raw,
                format,
                MTLTextureType::Type2DArray,
                2,
                1,
                CopyExtent {
                    width: resolution.x,
                    height: resolution.y,
                    depth: 1,
                },
                Some(owner),
            )
        };
        Ok(unsafe {
            device.create_texture_from_hal::<Metal>(
                texture,
                &wgpu::TextureDescriptor {
                    label: Some("OpenXR stereo image"),
                    size: wgpu::Extent3d {
                        width: resolution.x,
                        height: resolution.y,
                        depth_or_array_layers: 2,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                wgpu::TextureUses::UNINITIALIZED,
                false,
            )
        })
    }

    fn init_graphics(
        _app_info: &AppInfo,
        xr: &openxr::Instance,
        system: openxr::SystemId,
        _cfg: Option<&OxrManualGraphicsConfig>,
        settings: &WgpuSettings,
    ) -> Result<(WgpuGraphics, Self::SessionCreateInfo)> {
        let required = xr.graphics_requirements::<Self>(system)?.metal_device;
        let instance = metal_instance(settings);
        let adapter = block_on(instance.enumerate_adapters(Backends::METAL))
            .into_iter()
            .find(|adapter| {
                // SAFETY: Only Metal adapters are enumerated; the HAL guard is borrowed
                // for identity comparison and never mutates or releases the device.
                unsafe { adapter.as_hal::<Metal>() }.is_some_and(|native| {
                    ptr::from_ref(native.raw_device())
                        .cast_mut()
                        .cast::<c_void>()
                        == required
                })
            })
            .ok_or(OxrError::NoMatchingMetalDevice(required as usize))?;
        let graphics = create_graphics(instance, adapter, settings)?;
        // SAFETY: The returned WgpuGraphics owns this queue; session creation retains
        // another native reference before it can outlive that owner.
        let queue =
            unsafe { graphics.1.as_hal::<Metal>() }.expect("Metal adapter produced a Metal queue");
        let command_queue = ptr::from_ref(queue.as_raw()).cast_mut().cast();
        drop(queue);
        Ok((graphics, MetalSessionCreateInfo { command_queue }))
    }

    unsafe fn create_session(
        instance: &openxr::Instance,
        system_id: openxr::SystemId,
        info: &Self::SessionCreateInfo,
        chain: &mut OxrSessionCreateNextChain,
        drop_guard: Box<dyn Any + Send + Sync>,
    ) -> openxr::Result<(
        openxr::Session<Self>,
        openxr::FrameWaiter,
        openxr::FrameStream<Self>,
    )> {
        let binding = sys::GraphicsBindingMetalKHR {
            ty: sys::GraphicsBindingMetalKHR::TYPE,
            next: chain.chain_pointer(),
            command_queue: info.command_queue,
        };
        let create_info = sys::SessionCreateInfo {
            ty: sys::SessionCreateInfo::TYPE,
            next: ptr::from_ref(&binding).cast(),
            create_flags: Default::default(),
            system_id,
        };
        let mut session = sys::Session::NULL;
        // SAFETY: The binding and optional extension chain remain valid for this call.
        let result = unsafe {
            (instance.fp().create_session)(instance.as_raw(), &create_info, &mut session)
        };
        if result.into_raw() < 0 {
            return Err(result);
        }
        // SAFETY: Successful native creation transferred one session handle. Its guard
        // retains the exact Metal queue until xrDestroySession has completed.
        Ok(unsafe { openxr::Session::from_raw(instance.clone(), session, drop_guard) })
    }

    fn init_fallback_graphics(
        _app_info: &AppInfo,
        _cfg: &OxrManualGraphicsConfig,
        settings: &WgpuSettings,
    ) -> Result<WgpuGraphics> {
        let instance = metal_instance(settings);
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: settings.power_preference,
            force_fallback_adapter: settings.force_fallback_adapter,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))?;
        create_graphics(instance, adapter, settings)
    }
}

fn metal_instance(settings: &WgpuSettings) -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: Backends::METAL,
        flags: settings.instance_flags,
        memory_budget_thresholds: settings.instance_memory_budget_thresholds,
        display: None,
        backend_options: wgpu::BackendOptions::default(),
    })
}

fn create_graphics(
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    settings: &WgpuSettings,
) -> Result<WgpuGraphics> {
    let info = adapter.get_info();
    let (features, limits) = device_features_and_limits(
        adapter.features(),
        adapter.limits(),
        info.device_type,
        settings,
    );
    let descriptor = DeviceDescriptor {
        label: settings.device_label.as_deref(),
        required_features: features,
        required_limits: limits,
        // SAFETY: Mirrors Bevy's renderer policy for caller-selected experimental features.
        experimental_features: unsafe { ExperimentalFeatures::enabled() },
        memory_hints: settings.memory_hints.clone(),
        default_queue: Default::default(),
        trace: wgpu::Trace::Off,
    };
    let (device, queue) = block_on(adapter.request_device(&descriptor))?;
    Ok(WgpuGraphics(device, queue, info, adapter, instance))
}
