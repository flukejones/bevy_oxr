#[cfg(feature = "gizmos")]
use bevy_app::{App, Plugin, PostUpdate};
#[cfg(feature = "gizmos")]
use bevy_color::palettes::css;
use bevy_ecs::component::Component;
#[cfg(feature = "gizmos")]
use bevy_ecs::{query::With, schedule::IntoScheduleConfigs as _, system::Query};
#[cfg(feature = "gizmos")]
use bevy_gizmos::gizmos::Gizmos;
use bevy_transform::components::Transform;
#[cfg(feature = "gizmos")]
use bevy_transform::{TransformSystems, components::GlobalTransform};

#[derive(Clone, Copy, Component)]
#[require(Transform)]
pub struct GenericTracker;

#[cfg(feature = "gizmos")]
pub struct GenericTrackerGizmoPlugin;

#[cfg(feature = "gizmos")]
impl Plugin for GenericTrackerGizmoPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostUpdate, draw_gizmos.after(TransformSystems::Propagate));
    }
}

#[cfg(feature = "gizmos")]
fn draw_gizmos(query: Query<&GlobalTransform, With<GenericTracker>>, mut gizmos: Gizmos) {
    for transform in query {
        gizmos.axes(*transform, 0.05);
        gizmos.sphere(transform.to_isometry(), 0.05, css::PINK);
    }
}
