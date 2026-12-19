"""Mathematical graphics and animation, sharing the same mobjects.

Named imports load only their providers. The Studio star import also
resolves the animation API for existing scenes. See docs/notebook_graphics_plan.md.
"""

from importlib import import_module as _import_module
from importlib.machinery import PathFinder as _PathFinder

from ._compat import install as _install_compat

_install_compat()
del _install_compat

# Constants are synchronized when a scene changes its frame resolution.
# Bind the CE config object after constants import the config module.
from . import constants as _constants
from .constants import *
from .ce_config import config


def _exports(groups):
    return {name: module for module, names in groups.items() for name in names.split()}


_GRAPHICS = _exports({
    "mobject.mobject": "Mobject Group Point override_animate",
    "mobject.geometry": (
        "TipableVMobject Arc ArcBetweenPoints CurvedArrow CurvedDoubleArrow Circle Dot "
        "SmallDot Ellipse AnnularSector Sector Annulus Line DashedLine TangentLine Elbow "
        "StrokeArrow Arrow Vector CubicBezier Polygon Polyline RegularPolygon Triangle "
        "ArrowTip Rectangle Square Squircle RoundedRectangle"
    ),
    "mobject.types.vectorized_mobject": (
        "VMobject VGroup CurvesAsSubmobjects DashedVMobject VectorizedPoint"
    ),
    "mobject.svg.tex_mobject": "Tex MathTex",
    "mobject.svg.text_backend": "portable_text",
    "mobject.svg.text_mobject": "Text MarkupText Code register_font",
    "mobject.numbers": "DecimalNumber Integer",
    "mobject.types.surface": "Surface SGroup",
    "mobject.types.vmobject_3d": "VMobject3D Circle3D Text3D",
    "mobject.three_dimensions": (
        "Sphere Cube Torus Cylinder Cone Line3D Disk3D Square3D Rectangle3D Prism "
        "Squircle3D Dodecahedron"
    ),
    "mobject.coordinate_systems": (
        "Axes ThreeDAxes NumberPlane ComplexPlane CoordinateSystem"
    ),
    "mobject.shape_matchers": "SurroundingRectangle BackgroundRectangle Cross Underline",
    "mobject.mobject_update_utils": (
        "always f_always always_redraw always_rotate always_shift "
        "assert_is_mobject_method cycle_animation turn_animation_into_updater"
    ),
    "utils.rate_functions": (
        "linear smooth there_and_back there_and_back_with_pause rush_into rush_from "
        "slow_into double_smooth exponential_decay lingering not_quite_there "
        "running_start squish_rate_func wiggle smootherstep"
    ),
    "mobject.frame": "FullScreenRectangle ScreenRectangle",
    "mobject.functions": "FunctionGraph ImplicitFunction",
    "mobject.matrix": "DecimalMatrix IntegerMatrix Matrix MobjectMatrix",
    "mobject.number_line": "NumberLine UnitInterval",
    "mobject.svg.brace": "Brace BraceLabel BraceText",
    "mobject.svg.svg_mobject": "SVGMobject VMobjectFromSVGPath",
    "mobject.table": "Table MathTable",
    "mobject.types.dot_cloud": "DotCloud TrueDot",
    "mobject.types.image_mobject": "ImageMobject",
    "mobject.types.point_cloud_mobject": "PGroup PMobject",
    "mobject.value_tracker": "ComplexValueTracker ValueTracker",
    "utils.bezier": (
        "bezier get_smooth_cubic_bezier_handle_points integer_interpolate interpolate "
        "inverse_interpolate is_closed match_interpolate mid partial_bezier_points"
    ),
    "utils.color": (
        "average_color color_gradient color_to_int_rgb color_to_int_rgba color_to_rgb "
        "color_to_rgba hex_to_rgb interpolate_color invert_color random_bright_color "
        "random_color rgb_to_color rgb_to_hex rgba_to_color ManimColor"
    ),
    "utils.dict_ops": "merge_dicts_recursively",
    "utils.family_ops": "extract_mobject_family_members",
    "utils.file_ops": "guarantee_existence",
    "utils.images": "get_full_raster_image_path invert_image",
    "utils.iterables": (
        "adjacent_n_tuples adjacent_pairs list_difference_update list_update listify "
        "make_even remove_list_redundancies"
    ),
    "utils.paths": "clockwise_path counterclockwise_path path_along_arc straight_path",
    "utils.simple_functions": "binary_search choose clip sigmoid",
    "utils.space_ops": (
        "R3_to_complex angle_axis_from_quaternion angle_between_vectors angle_of_vector "
        "center_of_mass compass_directions complex_func_to_R3_func complex_to_R3 cross2d "
        "find_intersection get_unit_normal get_winding_number "
        "line_intersection midpoint normalize quaternion_conjugate "
        "quaternion_from_angle_axis quaternion_mult rotate_vector rotation_about_z "
        "rotation_matrix thick_diagonal z_to_vector"
    ),
    "mobject.ce_shapes": (
        "Angle DoubleArrow LabeledDot Paragraph RegularPolygram RightAngle Star Title "
        "VDict"
    ),
    "plotting": "plot lm",
})

_ANIMATION = _exports({
    "scene.scene": "Scene ThreeDScene MovingCameraScene",
    "scene.function_scene": (
        "play wait wait_until pause next_section add remove clear bring_to_front "
        "bring_to_back add_sound set_background_color set_camera_orientation "
        "begin_ambient_camera_rotation stop_ambient_camera_rotation"
    ),
    "animation.animation": "Animation",
    "animation.creation": (
        "ShowCreation DrawBorderThenFill ShowIncreasingSubsets ShowSubmobjectsOneByOne "
        "AddTextWordByWord AddTextLetterByLetter ShowPartial"
    ),
    "compatibility": (
        "Uncreate Write Unwrite Rotate Create Shift MoveTo Scale Wait Broadcast "
        "Circumscribe SpinInFromNothing Wiggle"
    ),
    "animation.transform": (
        "Transform ReplacementTransform TransformFromCopy MoveToTarget ApplyMethod "
        "ApplyPointwiseFunction ApplyPointwiseFunctionToCenter ApplyFunction ApplyMatrix "
        "ApplyComplexFunction FadeToColor ScaleInPlace ShrinkToCenter Restore Swap "
        "CyclicReplace"
    ),
    "animation.fading": (
        "Fade FadeIn FadeOut FadeInFromPoint FadeOutToPoint FadeTransform "
        "FadeTransformPieces VFadeIn VFadeOut VFadeInThenOut"
    ),
    "animation.composition": "AnimationGroup Succession LaggedStart LaggedStartMap",
    "animation.growing": "GrowFromPoint GrowFromCenter GrowFromEdge GrowArrow",
    "animation.movement": (
        "Homotopy SmoothedVectorizedHomotopy ComplexHomotopy PhaseFlow MoveAlongPath"
    ),
    "animation.indication": (
        "FocusOn Indicate Flash CircleIndicate ShowPassingFlash VShowPassingFlash "
        "FlashAround FlashUnder ShowCreationThenDestruction ShowCreationThenFadeOut "
        "AnimationOnSurroundingRectangle ShowPassingFlashAround "
        "ShowCreationThenDestructionAround ShowCreationThenFadeAround ApplyWave "
        "WiggleOutThenIn TurnInsideOut FlashyFadeIn"
    ),
    "animation.rotation": "Rotating",
    "animation.changing": "AnimatedBoundary TracedPath",
    "animation.update": "UpdateFromFunc UpdateFromAlphaFunc MaintainPositionRelativeTo",
    "camera.camera": "Camera ThreeDCamera",
    "rendering.shader_wrapper": "ShaderWrapper",
    "camera.native_gl_camera": "NativeGLCamera NativeGLThreeDCamera",
    "scene.scene_file_writer": "SceneFileWriter",
    "utils.space_ops": "earclip_triangulation",
    "utils.sounds": "get_full_sound_file_path",
    "animation.transform_matching_parts": (
        "TransformMatchingParts TransformMatchingShapes TransformMatchingStrings "
        "TransformMatchingTex"
    ),
})


# The public name differs from the defining module's spelling.
_ALIASES = {
    "MovingCameraScene": "Scene",
    "Text3D": "Text",
    "ShowPassingFlashCreation": "ShowPassingFlash",
}
# TexText, FlickerIn and ShowPassingFlashCreation are available by name
# and in the CLI's implicit namespace, historically outside the star list.
_PROVIDERS = {**_GRAPHICS, "TexText": "mobject.svg.tex_mobject"}
_SUBMODULES = {"event_handler", "mobject", "performance", "plotting"}
__all__ = [
    "config", *(name for name in dir(_constants) if name.isupper()),
    *_GRAPHICS,
]

# Look only inside this package. A second, editable checkout can otherwise
# supply a scene module even when the notebook package has no runtime.
# An empty scene directory left by an uninstall is a namespace, not Studio.
_scene_spec = _PathFinder.find_spec(__name__ + ".scene", __path__)
_HAS_STUDIO = _scene_spec is not None and _scene_spec.loader is not None
if _HAS_STUDIO:
    __all__.extend(_ANIMATION)
    _PROVIDERS.update(_ANIMATION)
    _PROVIDERS.update(
        FlickerIn="animation.fading", ShowPassingFlashCreation="animation.creation"
    )
    _SUBMODULES.update((
        "animation", "camera", "compatibility", "event_constants", "rendering", "scene",
    ))


def __getattr__(name):
    if name in _PROVIDERS:
        module = _import_module("." + _PROVIDERS[name], __name__)
        value = getattr(module, _ALIASES.get(name, name))
    elif name in _SUBMODULES:
        value = _import_module("." + name, __name__)
    elif name in _ANIMATION:
        raise AttributeError(f"{name} requires Studio. Run pip install 'manims[studio]'.")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(globals().keys() | _PROVIDERS.keys() | _SUBMODULES)
