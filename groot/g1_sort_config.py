"""new_embodiment modality config for G1 + Inspire sort3 (DATA_CONTRACT.md section 5)."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

KEYS = ["left_wrist_eef_9d", "right_wrist_eef_9d", "hands"]
# Absolute on purpose: the fixed wrist quats and idle right wrist stay exactly constant.
ABS = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)

g1_inspire_sort3 = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=KEYS, sin_cos_embedding_keys=["hands"]),
    "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=KEYS, action_configs=[ABS, ABS, ABS]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(g1_inspire_sort3, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
