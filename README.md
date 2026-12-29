# ComfyUI_Hjh_nodes

A custom node pack for [ComfyUI](https://github.com/comfyanonymous/ComfyUI),
providing a set of `HJH`-prefixed nodes for image, video, audio, mask,
face, segmentation and model workflows.

## Node categories

The pack registers **147 node mappings** (as asserted by the repository's
own registration tests). Nodes are organized by module:

| Module | Area |
| --- | --- |
| `io_nodes.py` | Load/save and copy nodes for images, video and audio (including `HjhLoadAudio`, `HjhSaveAudio`, `HjhLoadVideo`, `HjhSaveVideo`) |
| `image_nodes.py` | Image processing, background removal (rembg ONNX models) and related operations |
| `crop_nodes.py` | Crop and box-related nodes |
| `mask_nodes.py` | Mask generation, measurement and composition nodes |
| `face_nodes.py` | Face detection, recognition, landmark, alignment, enhancement and face-swap nodes |
| `segment_nodes.py` | Segmentation nodes backed by SAM / YOLO / FastSAM / YOLOE (via `ultralytics`) and BiRefNet |
| `model_nodes.py` | Model loading nodes (e.g. rembg, face, upscale models) |
| `util_nodes.py` | Utility nodes |
| `logic_nodes.py` | Logic / control-flow nodes |
| `workflow_nodes.py` | Workflow helper nodes |

Some domains are optional: if their third-party dependencies are missing,
those domains are skipped at import time and the rest of the pack still
loads. See `requirements.txt` for the dependency list.

## Installation

1. Clone this repository into ComfyUI's `custom_nodes` directory:

   ```bash
   git clone https://github.com/petercham/ComfyUI_Hjh_nodes.git ComfyUI/custom_nodes/ComfyUI_Hjh_nodes
   ```

2. Install the Python dependencies (from the pack directory):

   ```bash
   pip install -r requirements.txt
   ```

3. Restart ComfyUI. The nodes appear under the `HJH` category.

## Model weights

This package does **not** bundle any model weights. Nodes that need a
model expect the user to download the official weights themselves and
place or point them at the corresponding ComfyUI host model directories
(via the host `extra_models_config` configuration where applicable).
For example, the BiRefNet nodes can fetch safetensors weights through
the `AutoDownloadBiRefNetModel` node from HuggingFace; other models
(e.g. rembg ONNX models used by `model_nodes.py`) are loaded from the
host model folders configured by the user.

## License

This project is released under the MIT License. See [LICENSE](LICENSE)
for the full text.

Third-party code absorbed into this repository keeps its own copyright
and license notices; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)
for the registry of absorbed components (currently the BiRefNet
implementation from `ComfyUI_BiRefNet_ll`, MIT).
