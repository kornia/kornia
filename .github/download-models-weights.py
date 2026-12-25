# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Pre-populate the torch hub cache with the checkpoints CI needs.

CI restores the resulting ``weights/`` directory before the test and doctest
jobs, so a checkpoint listed here is never fetched from inside a test run. One
that is *missing* is fetched live by every matrix cell at once, which is how
unauthenticated jobs trip the rate limits of huggingface.co and github.com and
fail with what looks like a dead URL. ``tests/core/test_weights_prefetch.py``
guards against that: every checkpoint kornia can request must be listed here or
explicitly exempted there.

Keys are the **cache filename** kornia will look for, not a friendly name.
That is usually the basename of the primary URL, but not always -- LightGlue
pins names such as ``superpoint_lightglue_v0-1_arxiv-pth`` -- and a key that
disagrees stores the file where nothing looks for it, leaving the cache
silently useless. Values mirror the URL list in kornia, so the fallback source
and the retry/backoff of :func:`kornia.core.download.load_state_dict_from_url`
apply to the prefetch too. For converted checkpoints CI only uses the zip
source, even when the producer itself can load a legacy fallback.

A ``.safetensors`` key is fetched with :func:`kornia.core.download_file_from_url`
and checked with :func:`kornia.core.check_safetensors`. Converted checkpoints
are checked for zip format and restricted loading. Other checkpoints go
through ``load_state_dict_from_url``.
"""

import argparse
import logging
import os

import torch

from kornia.core import check_safetensors, download_file_from_url
from kornia.core.download import _with_legacy_fallback, load_state_dict_from_url

logger = logging.getLogger(__name__)

# Format: "<cache filename>": "<url>" | ["<primary url>", "<fallback url>"]
MODELS: dict[str, "str | list[str]"] = {
    # Reference tensors used by conftest.py's data fixture. Prefetch these once
    # before the matrix so every job does not download them on a cold cache.
    "loftr_outdoor_and_homography_data.safetensors": (
        "https://raw.githubusercontent.com/kornia/data_test/"
        "03fadefd3a50668a694a16bde125592d1062311a/loftr_outdoor_and_homography_data.safetensors"
    ),
    "loftr_indoor_and_fundamental_data.safetensors": (
        "https://raw.githubusercontent.com/kornia/data_test/"
        "03fadefd3a50668a694a16bde125592d1062311a/loftr_indoor_and_fundamental_data.safetensors"
    ),
    "adalam_test.safetensors": (
        "https://raw.githubusercontent.com/kornia/data_test/"
        "03fadefd3a50668a694a16bde125592d1062311a/adalam_test.safetensors"
    ),
    "adalam_test_6660.safetensors": (
        "https://raw.githubusercontent.com/kornia/data_test/"
        "03fadefd3a50668a694a16bde125592d1062311a/adalam_test_6660.safetensors"
    ),
    "knchurch_disk.safetensors": (
        "https://raw.githubusercontent.com/kornia/data_test/"
        "03fadefd3a50668a694a16bde125592d1062311a/knchurch_disk.safetensors"
    ),
    "xfeat_reference.safetensors": (
        "https://raw.githubusercontent.com/kornia/data_test/"
        "03fadefd3a50668a694a16bde125592d1062311a/xfeat_reference.safetensors"
    ),
    "eloftr_outdoor_reference.safetensors": (
        "https://raw.githubusercontent.com/kornia/data_test/"
        "03fadefd3a50668a694a16bde125592d1062311a/eloftr_outdoor_reference.safetensors"
    ),
    # -- detectors, descriptors and orientation estimators -------------------
    # AffNet + OriNet: LAFAffNetShapeEstimator / LAFOrienter, and every composite
    # built on them (GFTTAffNetHardNet, KeyNetHardNet, KeyNetAffNetHardNet).
    "AffNet-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/affnet/resolve/main/AffNet-zip.pth",
        "https://github.com/ducha-aiki/affnet/raw/master/pretrained/AffNet.pth",
    ),
    "OriNet-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/orinet/resolve/main/OriNet-zip.pth",
        "https://github.com/ducha-aiki/affnet/raw/master/pretrained/OriNet.pth",
    ),
    # KeyNet detector: KeyNetDetector(True), used by KeyNetHardNet.
    "keynet_pytorch-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/keynet/resolve/main/keynet_pytorch-zip.pth",
        "https://github.com/axelBarroso/Key.Net-Pytorch/raw/main/model/weights/keynet_pytorch.pth",
    ),
    # HardNet: the default descriptor of LAFDescriptor, so nearly every composite.
    "checkpoint_liberty_with_aug-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/hardnet/resolve/main/checkpoint_liberty_with_aug-zip.pth",
        (
            "https://github.com/DagnyT/hardnet/raw/master/pretrained/train_liberty_with_aug/"
            "checkpoint_liberty_with_aug.pth"
        ),
    ),
    # HardNet8: HardNet8() loads these by default, as test_pretrained_mode.py does.
    "hardnet8v2.pt": [
        "https://huggingface.co/kornia/hardnet/resolve/main/hardnet8v2.pt",
        "https://cmp.felk.cvut.cz/~mishkdmy/hardnet8v2.pt",
    ],
    # Patch descriptors with pretrained smoke/jit tests.
    "HyNet_LIB-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/hynet/resolve/main/HyNet_LIB-zip.pth",
        "https://github.com/ducha-aiki/Key.Net-Pytorch/raw/main/model/HyNet/weights/HyNet_LIB.pth",
    ),
    "sosnet_32x32_liberty-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/sosnet/resolve/main/sosnet_32x32_liberty-zip.pth",
        "https://github.com/yuruntian/SOSNet/raw/master/sosnet-weights/sosnet_32x32_liberty.pth",
    ),
    "tfeat-liberty-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/tfeat/resolve/main/tfeat-liberty-zip.pth",
        "https://github.com/vbalnt/tfeat/raw/master/pretrained-models/tfeat-liberty.params",
    ),
    # MKD whitening models: TestMKDDescriptor parametrizes over all three kernels.
    "mkd-concat-64-zip.pth": "https://huggingface.co/kornia/mkd/resolve/main/mkd-concat-64-zip.pth",
    "mkd-polar-64-zip.pth": "https://huggingface.co/kornia/mkd/resolve/main/mkd-polar-64-zip.pth",
    "mkd-cart-64-zip.pth": "https://huggingface.co/kornia/mkd/resolve/main/mkd-cart-64-zip.pth",
    # DISK - feature extraction (DISK.from_pretrained doctest and tests)
    "depth-save-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/disk/resolve/main/depth-save-zip.pth",
        "https://raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth",
    ),
    # -- matchers ------------------------------------------------------------
    # LoFTR: tests instantiate both the outdoor and indoor weights.
    "loftr_outdoor.ckpt": [
        "https://huggingface.co/kornia/loftr/resolve/main/loftr_outdoor.ckpt",
        "https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt",
    ],
    "loftr_indoor.ckpt": [
        "https://huggingface.co/kornia/loftr/resolve/main/loftr_indoor.ckpt",
        "https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_indoor.ckpt",
    ],
    # EfficientLoFTR: its tests instantiate the outdoor weights.
    "eloftr_outdoor.safetensors": (
        "https://huggingface.co/kornia/Efficient_LOFTR/resolve/main/eloftr_outdoor.safetensors"
    ),
    # LightGlue pins its own cache names; these keys are not the URL basenames.
    "superpoint_lightglue_v0-1_arxiv-pth": [
        "https://huggingface.co/kornia/lightglue/resolve/main/superpoint_lightglue.pth",
        "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth",
    ],
    "doghardnet_v0-1_arxiv-pth": [
        "https://huggingface.co/kornia/lightglue/resolve/main/doghardnet_lightglue.pth",
        "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/doghardnet_lightglue.pth",
    ],
    "disk_lightglue_v0-1_arxiv-pth": [
        "https://huggingface.co/kornia/lightglue/resolve/main/disk_lightglue.pth",
        "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth",
    ],
    # -- DeDoDe --------------------------------------------------------------
    # Only the pair the ``DeDoDe.from_pretrained`` doctest builds: ``TestDeDoDe``
    # uses random weights, so every other variant -- and the 1.2 GB DINOv2
    # backbone the G descriptor pulls -- would be cached for nothing.
    "dedode_detector_L_v2.pth": [
        "https://huggingface.co/kornia/dedode/resolve/main/dedode_detector_L_v2.pth",
        "https://github.com/Parskatt/DeDoDe/releases/download/v2/dedode_detector_L_v2.pth",
    ],
    "dedode_descriptor_B.pth": [
        "https://huggingface.co/kornia/dedode/resolve/main/dedode_descriptor_B.pth",
        "https://github.com/Parskatt/DeDoDe/releases/download/dedode_pretrained_models/dedode_descriptor_B.pth",
    ],
    # -- line, edge and object models ---------------------------------------
    "sold2_wireframe-zip.pth": _with_legacy_fallback(
        "https://huggingface.co/kornia/sold2/resolve/main/sold2_wireframe-zip.pth",
        "https://cmp.felk.cvut.cz/~mishkdmy/models/sold2_wireframe.pth",
    ),
    "DexiNed_BIPED_10.pth": [
        "https://huggingface.co/kornia/dexined/resolve/main/DexiNed_BIPED_10.pth",
        "https://cmp.felk.cvut.cz/~mishkdmy/models/DexiNed_BIPED_10.pth",
    ],
    "yunet_final.pth": [
        "https://huggingface.co/kornia/yunet/resolve/main/yunet_final.pth",
        "https://github.com/kornia/data/raw/main/yunet_final.pth",
    ],
    "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth": [
        "https://huggingface.co/kornia/rt_detr/resolve/main/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth",
    ],
    "vit_b-16.pth": "https://huggingface.co/kornia/vit_b16_augreg_i21k_r224/resolve/main/vit_b-16.pth",
    # ViT-S/32: TestVisionTransformer.test_from_config_pretrained. Its Hub repository is the
    # one ViT repository off the naming pattern, so the cached copy also guards that URL.
    "vit_s-32.pth": "https://huggingface.co/kornia/vit_s32_i21k_augreg_i21k_r224/resolve/main/vit_s-32.pth",
    # ALIKED and XFeat: ``tests/feature/test_pretrained_mode.py`` builds them
    # pretrained, and so does ``generate_examples.main``, once per docs build;
    # the docs job restores this same cache.
    "aliked-n16.pth": [
        "https://huggingface.co/kornia/aliked/resolve/main/aliked-n16.pth",
        "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth",
    ],
    "xfeat.pt": "https://github.com/verlab/accelerated_features/raw/main/weights/xfeat.pt",
    # CLIDD: the slow parity test and test_pretrained_mode load A48, and generate_examples.main
    # loads the default L64. The cache names carry a prefix; the release names its files A48.pth.
    "clidd_A48.pth": "https://github.com/HITCSC/CLIDD/releases/download/v1.0/A48.pth",
    "clidd_L64.pth": "https://github.com/HITCSC/CLIDD/releases/download/v1.0/L64.pth",
    # -- deblurring ----------------------------------------------------------
    # DeFMO(True): smoke and jit tests instantiate both halves.
    "encoder_best-zip.pth": "https://huggingface.co/kornia/defmo/resolve/main/encoder_best-zip.pth",
    "rendering_best-zip.pth": "https://huggingface.co/kornia/defmo/resolve/main/rendering_best-zip.pth",
    # -- super-resolution ----------------------------------------------------
    # SmallSRNet(pretrained=True): about 240 KB; its two slow tests skip unless it is cached.
    "superres_epoch100-44c6958e-zip.pth": "https://huggingface.co/kornia/small_sr/resolve/main/superres_epoch100-44c6958e-zip.pth",
}


def _check_zip_checkpoint(path: str) -> None:
    # Match torch.load's local file header check. A 2.15 producer can also load pre-1.6
    # bytes, but a 2.16 consumer restoring the same cache cannot (#7127).
    with open(path, "rb") as stream:
        if stream.read(4) != b"PK\x03\x04":
            raise ValueError(f"Expected a zip checkpoint at {path}")
    torch.load(path, map_location="cpu", weights_only=True)


def _prefetch(file_name: str, url: str | list[str]) -> None:
    # Don't pass model_dir - use the default from torch.hub.set_dir()
    # This ensures files go to {hub_dir}/checkpoints/ matching test behavior.
    # file_name is pinned so the entry lands where kornia will look for it.
    if file_name.endswith(".safetensors"):
        download_file_from_url(url, file_name=file_name, validate=check_safetensors)
    elif file_name.endswith("-zip.pth"):
        primary = url if isinstance(url, str) else url[0]
        download_file_from_url(primary, file_name=file_name, validate=_check_zip_checkpoint)
    else:
        load_state_dict_from_url(url, map_location=torch.device("cpu"), file_name=file_name)


if __name__ == "__main__":
    # Configured here rather than at import time: the drift guard imports this
    # file to read MODELS, and a test helper has no business installing a handler
    # on the root logger for the rest of the session.
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser("WeightsDownloader")
    parser.add_argument("--target_directory", "-t", required=False, default="weights")

    args = parser.parse_args()

    # Set torch.hub directory - files will go to {target_directory}/checkpoints/
    torch.hub.set_dir(args.target_directory)
    # For HuggingFace model caching
    os.environ["HF_HOME"] = args.target_directory

    logger.info(f"Downloading models to: {torch.hub.get_dir()}/checkpoints/")

    # A failure is recorded rather than raised, so one run reports every dead
    # source instead of the first one and then stopping -- with two sources and
    # three attempts each behind every entry, finding them one push at a time is
    # expensive. The exit code still fails the job: ``actions/cache`` does not
    # save on a failed job, and the test matrix is gated on this one
    # (``needs: [pre-tests]``), so a missing checkpoint stops CI rather than
    # letting every matrix cell fetch it live.
    failed: list[str] = []
    for file_name, url in MODELS.items():
        logger.info(f"Downloading `{file_name}` from `{url if isinstance(url, str) else url[0]}`...")
        try:
            _prefetch(file_name, url)
        except Exception as e:  # noqa: BLE001 - report every failure, not just the first
            logger.error(f"Failed to download `{file_name}`: {type(e).__name__}: {e}")
            failed.append(file_name)

    if failed:
        logger.error(f"{len(failed)} of {len(MODELS)} checkpoints could not be downloaded: {failed}")
        raise SystemExit(1)

    logger.info("All models downloaded successfully!")
    raise SystemExit(0)
