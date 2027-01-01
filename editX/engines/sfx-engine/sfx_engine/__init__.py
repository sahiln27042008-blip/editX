"""sfx_engine: Autonomous AI-ready SFX & ambience engine (Tier 5 / v5.0)."""

from .pipeline import render_sfx_timeline
from .library import index_wav_directory
from .reverb import ReverbEngine, ACOUSTIC_PROFILES
from .spotter import spot_video_to_timeline
from .semantic import SemanticIndex, infer_category_from_query
from .cascade import HybridSoundCascade, CommandNeuralFoleyBackend
from .spatial import SpatialPose, SpatialTrajectory, render_surround_5_1_from_stereo
from .conductor import NarrativeArc, NarrativeConductor
from .stems import DELIVERY_SPECS, classify_stem
from .critic import audit_render_dir, QcReport
from .ingest import merge_engine_events
from .mcp_server import handle_rpc_message, serve_stdio

__all__ = [
    "render_sfx_timeline",
    "index_wav_directory",
    "ReverbEngine",
    "ACOUSTIC_PROFILES",
    "spot_video_to_timeline",
    "SemanticIndex",
    "infer_category_from_query",
    "HybridSoundCascade",
    "CommandNeuralFoleyBackend",
    "SpatialPose",
    "SpatialTrajectory",
    "render_surround_5_1_from_stereo",
    "NarrativeArc",
    "NarrativeConductor",
    "DELIVERY_SPECS",
    "classify_stem",
    "audit_render_dir",
    "QcReport",
    "merge_engine_events",
    "handle_rpc_message",
    "serve_stdio",
]
__version__ = "5.1.0"
