"""Pinned models in nnU-Net's folder format, separate from TotalSegmentator's catalog.

Metadata only: reading this imports neither PyTorch nor nnU-Net and starts no GPU.
Requests never download a model; scripts/download_segmentation_model.py does. A
checkpoint is a pickle, so a run checks every file against these hashes first, and
the worker then loads it with a restricted unpickler that runs no code from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from .config import ROOT


@dataclass(frozen=True, slots=True)
class NnunetModel:
    id: str
    name: str
    version: str
    label: str
    description: str
    license: str
    modalities: tuple[str, ...]
    # In nnU-Net label order, starting at label 1.
    labels: tuple[str, ...]
    # nnU-Net's fold "all" is one model trained on every case.
    folds: tuple[int | str, ...]
    tile_step_size: float
    # A zip archive, or a folder URL ending in "/" when the model is published as separate files or zips.
    url: str
    # Empty when the files are separate or in several zips; each file is still pinned below.
    archive_sha256: str
    files: dict[str, str]
    checkpoint: str = "checkpoint_final.pth"
    # The voxel axes of the training images, in nibabel's codes. MRSegmentator reoriented to LPS.
    axes: str = "LPS"
    # The model's folder inside the archive, when it is not the archive's root.
    archive_folder: str = ""
    # The names in the model's dataset.json, when 3DScan shows other names. For a region-based model, its
    # regions in output order.
    dataset_labels: tuple[str, ...] = ()
    # Pieces of a mask with fewer voxels than this are dropped; only voxels sharing a face join a piece.
    smallest_piece: int = 0
    # Another pinned model whose first label keeps the voxels this model sees, for a model
    # trained on skull-stripped images. Everything outside it is set to zero first.
    skull_strip: str = ""
    # The archive needs a sign-in to download, so it is installed from a file someone fetched.
    sign_in: bool = False
    # "nnunet" runs nnU-Net's predictor; "cas_net" runs ImageCAS-X's CAS-Net (scan3d/cas_net.py),
    # one network whose checkpoint is the only file and whose tile_step_size is its tile overlap.
    # "sc_crop" is a helper another model crops to (scan3d/sc_crop.py), never a task of its own. An nnU-Net
    # helper finds the liver instead (scan3d/liver_crop.py), and labels names the one label read from it.
    # "voxtell" finds a described structure in AI assist (scan3d/voxtell_engine.py), and "text_encoder"
    # is its optional encoder for descriptions outside its phrase bank; neither is a Segment task.
    # "disease_foundation" scores diseases organ by organ (scan3d/disease_findings.py), and is none either.
    engine: str = "nnunet"
    # Several zips under url, by name, each with its SHA-256; each pinned file comes from the first zip holding it.
    archives: dict[str, str] = field(default_factory=dict)
    # A helper whose box around the anatomy the image is cropped to first, and the box's margins in mm by
    # side, or for "all" of them; the model runs on the crop and its mask goes back into the full image.
    crop: str = ""
    crop_padding: dict[str, float] = field(default_factory=dict)
    # Off when upstream predicts without mirrored copies.
    mirror: bool = True
    # Each fold makes its own mask, and a voxel is kept where more than half the folds mark it, instead of
    # averaging the folds' scores.
    vote: bool = False
    # A stock nnU-Net trainer that builds the network, when the checkpoint names a trainer nnU-Net lacks.
    trainer: str = ""
    # Only each mask's largest piece is kept, on the full image; only voxels sharing a face join a piece.
    keep_largest: bool = False
    # Another pinned model that runs first: its labels crop this model's input and give it a second channel.
    # Both run on TotalSpineSeg's own 1 mm grid, and its numbering makes the labels (scan3d/totalspineseg.py).
    step1: str = ""
    # The value each label has in the model's output, when the values are not 1, 2, 3 and so on.
    label_values: tuple[int, ...] = ()
    # What a reader is told of an empty mask, for a model of structures everyone has, where one is never an answer.
    if_empty: str = ""
    # Shown in brackets after the model's outputs and in its task's label, when shorter than name.
    short_name: str = ""
    # Give the network the voxel sizes in the file's header, as upstream's SimpleITK reader does, not the
    # affine's. Off for a model that runs on its own crop or grid, where the worker follows upstream's own rule.
    header_spacing: bool = False
    # Record what PANTHER's own shape filter would say of the mask (scan3d/panther.py). Nothing acts on it.
    shape_filter: bool = False
    # Keep each connected piece's mean lesion softmax (scan3d/panther.py), for a model of background and one
    # label without a crop or a vote. It ranks the pieces, and nothing acts on it.
    candidate_scores: bool = False
    # For a model published in two places: the folder URL of each top folder in files that does not come from url.
    urls: dict[str, str] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.short_name or self.name


MODELS = {
    model.id: model
    for model in (
        NnunetModel(
            id="mrsegmentator",
            name="MRSegmentator",
            version="1.2.0",
            label="Whole body (MRSegmentator)",
            description="Structures on MRI and CT from a separate group's model. Results stay beside other models' results, so you can compare them.",
            license="Code Apache-2.0; the repository states no separate license for the weights",
            modalities=("CT", "MR"),
            labels=(
                "spleen",
                "right_kidney",
                "left_kidney",
                "gallbladder",
                "liver",
                "stomach",
                "pancreas",
                "right_adrenal_gland",
                "left_adrenal_gland",
                "left_lung",
                "right_lung",
                "heart",
                "aorta",
                "inferior_vena_cava",
                "portal_vein_and_splenic_vein",
                "left_iliac_artery",
                "right_iliac_artery",
                "left_iliac_vena",
                "right_iliac_vena",
                "esophagus",
                "small_bowel",
                "duodenum",
                "colon",
                "urinary_bladder",
                "spine",
                "sacrum",
                "left_hip",
                "right_hip",
                "left_femur",
                "right_femur",
                "left_autochthonous_muscle",
                "right_autochthonous_muscle",
                "left_iliopsoas_muscle",
                "right_iliopsoas_muscle",
                "left_gluteus_maximus",
                "right_gluteus_maximus",
                "left_gluteus_medius",
                "right_gluteus_medius",
                "left_gluteus_minimus",
                "right_gluteus_minimus",
            ),
            folds=(0, 1, 2, 3, 4),
            tile_step_size=0.5,
            url="https://github.com/hhaentze/MRSegmentator/releases/download/v1.2.0/weights.zip",
            archive_sha256="dd26c1b511908a1f2a752b7fe8f5ca9c5603fc3e69fa52f57bf3ccdd52ceb286",
            header_spacing=True,
            files={
                "dataset.json": "019686402ce0335ca90acaa188b8e423585bafcb47fbea1e055635172023efee",
                "plans.json": "cf5854736d759357cb7a88c7f3428f75e60bfa88ae7af0dcb7f22dbca8106fe3",
                "fold_0/checkpoint_final.pth": "30a73ea32621bcbffddffa044769ff6d609c2817f743923ce53e90afbf780100",
                "fold_1/checkpoint_final.pth": "bb122d2d84052ac7bfba5fcdcc2cd16b82185451696379cfe2a0208f1c6dd2da",
                "fold_2/checkpoint_final.pth": "efe53ee273454864cf4d0a1d5b26b7799c9ff486de971a9cb6e1d7760f4ad169",
                "fold_3/checkpoint_final.pth": "6897c318111b23a285322597730b6c31c9975a5bcc6fd16a8577135a203bf7a5",
                "fold_4/checkpoint_final.pth": "c2255425395e1c6b117746ad8e190fc3f9d9a8d995e1bd69db69a8ab0f5e019d",
            },
        ),
        NnunetModel(
            id="imagecasx_coronary",
            name="ImageCAS-X nnU-Net",
            version="zenodo-23894668",
            label="Coronary arteries (ImageCAS-X nnU-Net)",
            description="Coronary artery lumen on gated coronary CT angiography, from the ImageCAS-X benchmark's nnU-Net. It was trained at one centre on scans without artefacts. Results stay beside other models' results, so you can compare them.",
            license="Weights CC BY 4.0 (Zenodo record 23894668); code MIT",
            modalities=("CT",),
            labels=("coronary_arteries",),
            dataset_labels=("lumen",),
            folds=(0, 1, 2, 3, 4),
            tile_step_size=0.5,
            url="https://zenodo.org/records/23894668/files/pretrained_weights.zip",
            archive_sha256="4e5ec4510847ab5af561f906e21faed22aec574caa4a21517f2ebbf21dcdd334",
            archive_folder="pretrained_weights/nnunet/nnUNetTrainer__nnUNetPlans__3d_fullres",
            # The authors published only the best checkpoint of each fold.
            checkpoint="checkpoint_best.pth",
            # nnU-Net read the ImageCAS files unchanged, and all 800 ImageCAS-X label headers are LAS.
            axes="LAS",
            # The ImageCAS-X paper scores every method after this cleanup (appendix E.4).
            smallest_piece=100,
            header_spacing=True,
            files={
                "dataset.json": "43d1e6d7b11c3af807484ce1bb4c660f1ae83ca1934eebf7390e675ab24403da",
                "plans.json": "1d1d83ab3d0af4542f23ed047ea9769249e07058d85348ee483e95e757245e14",
                "fold_0/checkpoint_best.pth": "8150d2031b0f45431e2499daa8b172b19873f1fac9ce5e94b38f3f34c99933d5",
                "fold_1/checkpoint_best.pth": "409ca2a1a464b2dbd633575c8a91fab630a5427f6d59545e5e9cc2da5ad5fdd5",
                "fold_2/checkpoint_best.pth": "f79a1b4b3f6f3028434939774a137e52be7a4409edd1ab0e9a2fdb30afe0a691",
                "fold_3/checkpoint_best.pth": "18cf22acd8332cac77eb640216e358ea43c0ab6aba91e76e2e0056e83b87f86a",
                "fold_4/checkpoint_best.pth": "c4449840327b7d2275346531c98fa2fcc3f620df088d4a960918ed57070f29a2",
            },
        ),
        NnunetModel(
            id="imagecasx_cas_net",
            name="ImageCAS-X CAS-Net",
            short_name="CAS-Net",
            version="zenodo-23894668",
            label="Coronary arteries (CAS-Net)",
            description="Coronary artery lumen on gated coronary CT angiography, from the ImageCAS-X benchmark's CAS-Net, which scored above its nnU-Net with fewer stray pieces. It was trained at one centre on scans without artefacts. Results stay beside other models' results, so you can compare them.",
            license="Weights CC BY 4.0 (Zenodo record 23894668); network code MIT (ImageCAS-X's port; the original CAS-Net repository states no license)",
            modalities=("CT",),
            labels=("coronary_arteries",),
            folds=(),
            tile_step_size=0.5,
            url="https://zenodo.org/records/23894668/files/pretrained_weights.zip",
            archive_sha256="4e5ec4510847ab5af561f906e21faed22aec574caa4a21517f2ebbf21dcdd334",
            archive_folder="pretrained_weights",
            checkpoint="cas_net.pt",
            # It read the ImageCAS files with SimpleITK, unchanged, as LAS x, y, z arrays.
            axes="LAS",
            smallest_piece=100,
            engine="cas_net",
            header_spacing=True,
            files={"cas_net.pt": "f3e280b74e2f3c32ac122996100694fb7d1357f3aa2e582e5e6bb7461f90d6c1"},
        ),
        NnunetModel(
            id="hdbet_brain",
            name="HD-BET",
            version="zenodo-14445620",
            label="Brain (HD-BET)",
            description="The brain without skull, scalp or orbits on MRI of any contrast, from HD-BET 2.0. FLAMeS uses it to remove the skull first.",
            license="Weights CC BY-NC 4.0 (Zenodo record 14445620); code Apache-2.0",
            modalities=("MR",),
            labels=("brain",),
            folds=("all",),
            tile_step_size=0.5,
            url="https://zenodo.org/records/14445620/files/release_v1.5.0.zip",
            archive_sha256="125c40e2a19acd8827a42a0e922c6140ed5518e20ff7ccfadc0ebdf32e17dfc8",
            # FLAMeS's voxel order, so this model's mask lines up with FLAMeS's input.
            axes="LAS",
            header_spacing=True,
            files={
                "dataset.json": "aad907d0ec0abbd49da7eabacf640a768efd83e8e96e8b60322a2739b7de766a",
                "plans.json": "c4994d570255573277d57dfd2789a4c5c25dfe6c4c050625f1d186adbbcf8811",
                "fold_all/checkpoint_final.pth": "d31dc59b4c5fe0028070901870c44c0b526f48c507ce50804941344356df7b52",
            },
        ),
        NnunetModel(
            id="flames_ms_lesions",
            name="FLAMeS",
            version="hf-ea055ae",
            label="MS lesions (FLAMeS)",
            description="Multiple sclerosis white-matter lesions on a FLAIR series, from FLAMeS, an nnU-Net trained on 668 scans from three vendors at 1.5 and 3 T. HD-BET removes the skull first. Lesions under about 10 mm³ are often missed.",
            license="Weights CC BY-NC 4.0 (Hugging Face FrancescoLR/FLAMeS-model); HD-BET weights CC BY-NC 4.0",
            modalities=("MR",),
            labels=("white_matter_lesions",),
            dataset_labels=("Lesion",),
            folds=(0, 1, 2, 3, 4),
            tile_step_size=0.5,
            url="https://huggingface.co/FrancescoLR/FLAMeS-model/resolve/ea055aec0f55baa15d984c4fe92035aaa21c7b5c/Dataset004_WML.zip",
            archive_sha256="943f49d4997fc752322f0892b4aa6dcfce64f99a8a8c445d38785f54af09c277",
            archive_folder="Dataset004_WML/nnUNetTrainer_8000epochs__nnUNetPlans__3d_fullres",
            # Its training images are stored left to right, front to back, then foot to head, as
            # after registration to MNI152; which way each axis runs is unpublished. The model
            # mirrors on all three axes, so only the axis order matters.
            axes="LAS",
            skull_strip="hdbet_brain",
            header_spacing=True,
            files={
                "dataset.json": "833d31b097702f812940f9a8fd51eece30e75f3ba472ece975cbb657d671f06a",
                "plans.json": "387d1440eb8ef62a930623d4a0bf9ee4e4886e12a922977c2b60d7b90b791d33",
                "fold_0/checkpoint_final.pth": "4fc7db24e7c1541b59023df2a2f498a964eb629fe38f4eaec763297dd3fdf861",
                "fold_1/checkpoint_final.pth": "3966dd256074a0ea3c7d16c3a8e7412a6cb5071220df71b54745aeb50c33c33c",
                "fold_2/checkpoint_final.pth": "734be69b968cc6578bcf079bb79db166cd8f5edba0f0dc19a62bbe68021364d8",
                "fold_3/checkpoint_final.pth": "8e989caccdcf45368cc8f1ef8a00598f9f072c1fbe23e57458fc572fea434c3f",
                "fold_4/checkpoint_final.pth": "ff723a2eda28a7f78f75d96a993d029ea8f65aa3657f5aea7caab9b217792df2",
            },
        ),
        NnunetModel(
            id="sc_crop_detector",
            name="sc-crop",
            version="v0.0.11",
            label="Spinal cord box (sc-crop)",
            description="Finds the spinal cord, so the Spinal Cord Toolbox models see only the cord.",
            license="Code MIT (ivadomed/sc-crop); the ONNX files carry Ultralytics' AGPL-3.0 export notice",
            # A helper, so no modality offers it.
            modalities=(),
            labels=(),
            folds=(),
            tile_step_size=0.5,
            url="https://github.com/ivadomed/sc-crop/releases/download/v0.0.11/",
            archive_sha256="",
            engine="sc_crop",
            files={
                "det_model.onnx": "052abe794f3878422e2acc2df4e4942f995aab3788ad513bbcc92b66b16ee9c0",
                "cls_model.onnx": "25fc911e501ae944dbfb66546e36d32f26021e35506c2495b0f71d4ff6bf3d6b",
            },
        ),
        NnunetModel(
            id="sct_cord_ms_lesions",
            name="Spinal Cord Toolbox",
            version="r20260703",
            label="Spinal cord MS lesions (Spinal Cord Toolbox)",
            description="Multiple sclerosis lesions in the spinal cord on one series of the cord in T2, T2*, PSIR, STIR, MP2RAGE UNIT1 or T1, from the Spinal Cord Toolbox's nnU-Net, trained and tested on 4,428 images from 1,849 people at 23 centres. sc-crop finds the cord and crops to it first, so lesions outside the part it finds are missed.",
            license="Code MIT (ivadomed/seg-sc-ms-lesion-multicontrast), which states no separate license for the weights; sc-crop code MIT, and its detector files carry Ultralytics' AGPL-3.0 export notice",
            modalities=("MR",),
            labels=("spinal_cord_lesions",),
            dataset_labels=("lesion",),
            folds=(0, 1, 2, 3, 4),
            tile_step_size=0.5,
            url="https://github.com/ivadomed/seg-sc-ms-lesion-multicontrast/releases/download/r20260703/",
            archive_sha256="",
            # One zip per fold, each with the same dataset.json and plans.json.
            archives={
                "model_fold0.zip": "20ef069660539dac5281d3ff5b605894d134399231468333e61ca19822a06dda",
                "model_fold1.zip": "12f395c272a2e93f7c2d30f3bea1b538300ff5f856f3535f8dbebb8d122d434d",
                "model_fold2.zip": "54576d8a9717cec2c5fbea9b881c9285a05acd97edb451c097613557f2005493",
                "model_fold3.zip": "6ad1b124b6a29344f3f746e82c46414d7d7d5c7919c1a779eb026fda32aeb5d3",
                "model_fold4.zip": "41c66ccff635811bc705049a9d41cae1a93acd8f0dcb1fc2eab4564fa0f3cf1c",
            },
            archive_folder="nnUNetTrainerDiceCELoss_noSmooth_4000epochs__nnUNetResEncUNetL0p5x0p5x0p5_Model2_Plans__3d_fullres",
            # The release ships no final checkpoint.
            checkpoint="checkpoint_best.pth",
            # dataset.json's "RPI" in the toolbox's letters, which name where each axis starts.
            axes="LAS",
            crop="sc_crop_detector",
            # The release's crop_metadata.json.
            crop_padding={"superior": 40.0, "inferior": 100.0, "left": 20.0, "right": 20.0, "anterior": 20.0, "posterior": 20.0},
            mirror=False,
            vote=True,
            # The release's own trainer only changes the epoch count, and is code, so it is never fetched or run.
            trainer="nnUNetTrainerDiceCELoss_noSmooth",
            files={
                "dataset.json": "f812371e322e1bcd8ae1fc26014f6f48e68ea0aede76dc019c961176a306236c",
                "plans.json": "6f576aa2979d00e3f3d2c033801f8f15544ca10171fff5f1db51e1c970011b67",
                "fold_0/checkpoint_best.pth": "accdc77a95b7d82f9d25591735d6049cc6f303aa228c764c2fddede8ec202dac",
                "fold_1/checkpoint_best.pth": "66b7ff258599d528b3bdeb4af5d594f09fc42483faf6d8a634e8bb7caf925726",
                "fold_2/checkpoint_best.pth": "8f51d149ebf709572ee528176c078a88330be5e23c64636454d3d3466ed66f00",
                "fold_3/checkpoint_best.pth": "f4705a4be7e41a5e56320cd7f7cd0f74cc1dcff66f98f3aca61a48ba5f4b79d5",
                "fold_4/checkpoint_best.pth": "78eea456f582ff47036184c719e126e62d1295ba8a9ea099c493923d6fcdb887",
            },
        ),
        NnunetModel(
            id="sct_spinal_cord",
            name="Spinal Cord Toolbox",
            version="v4.0",
            label="Spinal cord (Spinal Cord Toolbox)",
            description="The spinal cord on one series of the cord in any common contrast, such as T2, T2*, T1, PSIR, STIR, MP2RAGE UNIT1, diffusion or MT, from the Spinal Cord Toolbox's contrast-agnostic nnU-Net, trained and tested on about 3,450 scans from 1,631 people, healthy and with cord disease. sc-crop finds the cord and crops to it first, so cord outside the box it finds is not marked, and only the largest piece is kept.",
            license="Code MIT (sct-pipeline/contrast-agnostic-softseg-spinalcord), which states no separate license for the weights; sc-crop code MIT, and its detector files carry Ultralytics' AGPL-3.0 export notice",
            modalities=("MR",),
            labels=("spinal_cord",),
            dataset_labels=("sc",),
            folds=(0,),
            tile_step_size=0.5,
            url="https://github.com/sct-pipeline/contrast-agnostic-softseg-spinalcord/releases/download/v4.0/model_contrast_agnostic_20260628.zip",
            archive_sha256="0b7e5cbea6ceb63d6e8cae4583af8fd91371d8235816d104e20837685b92bc52",
            archive_folder="model_contrast_agnostic_20260628/nnUNetTrainer__nnUNetPlans__3d_fullres",
            # The release ships one fold and no final checkpoint.
            checkpoint="checkpoint_best.pth",
            # dataset.json's "RPI" in the toolbox's letters, which name where each axis starts.
            axes="LAS",
            crop="sc_crop_detector",
            # The release's crop_metadata.json.
            crop_padding={"superior": 40.0, "inferior": 100.0, "left": 15.0, "right": 15.0, "anterior": 15.0, "posterior": 22.0},
            mirror=False,
            # The toolbox always keeps one cord for this task.
            keep_largest=True,
            files={
                "dataset.json": "e883293ba4bc093fd7a6c5599bcc1de6b3338c97002cd065ae04f9ea2e260436",
                "plans.json": "b8a3c0b245f3ecbf03ccb9ce69f3b18977ce5ca94e5e521a2445cdcca4a5e3e2",
                "fold_0/checkpoint_best.pth": "de46f09d42d623fb0ea6079aba680391e0136c03be4dd687f8c586320376d25d",
            },
        ),
        NnunetModel(
            id="breastdivider",
            name="BreastDivider",
            version="hf-e02a0ad",
            label="Breasts (BreastDivider)",
            description="The left and right breast on MRI of the breasts in any common sequence, from BreastDivider, an nnU-Net trained on 13,752 public scans. Its accuracy has been measured only against labels it helped make.",
            license="Weights CC BY-NC-SA 4.0 (Hugging Face ykirchhoff/BreastDividerModel); code Apache-2.0",
            modalities=("MR",),
            labels=("left_breast", "right_breast"),
            dataset_labels=("left", "right"),
            folds=("all",),
            tile_step_size=0.5,
            url="https://huggingface.co/ykirchhoff/BreastDividerModel/resolve/e02a0ad9c2200a20df4bbb490b8fd8d647337fb3/",
            archive_sha256="",
            # nnU-Net's reader turned every image to RAS, and the model never mirrors left to
            # right, so this order decides which breast is which.
            axes="RAS",
            header_spacing=True,
            files={
                "dataset.json": "0570e0acea9ee107c986732ed0656cb658e9e448ba9f3faa0391c136b9291e6a",
                "plans.json": "5618d66983c643e8558f4c67fac7101d7fa6cc52465fabf8ce2c576f9d7dab0b",
                "fold_all/checkpoint_final.pth": "18441fe5536ce9209d216f8a9ba6e6331c69f54a0acb3fa2fca6428214b92d18",
            },
        ),
        NnunetModel(
            id="mamamia_breast_tumour",
            name="MAMA-MIA nnU-Net",
            version="synapse-syn61906708.1",
            label="Breast tumour (MAMA-MIA nnU-Net)",
            description="The primary breast tumour on one post-contrast DCE phase, from the MAMA-MIA challenge baseline, an nnU-Net trained on 1,506 cases. It scored Dice 0.69 on 516 exams from three unseen centres. It can also mark enhancing tissue away from the tumour.",
            license="Weights CC BY-NC 4.0 (Synapse syn61906708)",
            modalities=("MR",),
            labels=("breast_tumour",),
            dataset_labels=("tumor",),
            folds=(0, 1, 2, 3, 4),
            tile_step_size=0.5,
            url="https://www.synapse.org/Synapse:syn61906708",
            archive_sha256="cac74adc7920d1f29b2302d4e91c5fcab3f76e895a0a9a4980c6068222fb486b",
            archive_folder="full_image_dce_mri_tumor_segmentation",
            sign_in=True,
            # Its training images kept their acquisition order: axial Duke scans and sagittal
            # I-SPY scans. Axial order suits axial DCE, and the model mirrors on all three axes.
            axes="LPS",
            header_spacing=True,
            files={
                "dataset.json": "cedd8b4e1e709784de09c41348b3a774541b38e5113ceb5a6fdc92301d5a6061",
                "plans.json": "15013ddf2434e407253d1a051871545a8d2ee055e5a7aa25c92c2a64137799a0",
                "fold_0/checkpoint_final.pth": "d9a4738be5b148a4fe367d50a73ad473b3395ce432a21695562c84d699dd73ee",
                "fold_1/checkpoint_final.pth": "99385966691e55081cf70400bb4d56f4c20165087d5af83c3dc335fb6d851174",
                "fold_2/checkpoint_final.pth": "197473a0ffaa43069a389305edef787adbde20939d48bfd4d5eb2f72560b538e",
                "fold_3/checkpoint_final.pth": "1e8eae1ad1ceaeb9cb374f3e2214473696feb84f1ffa0e7cb3454f5b26515b2a",
                "fold_4/checkpoint_final.pth": "24d8308c1e44d849b39983f4e059221abf8ffbecc85c76fcef91b11ceb8ac445",
            },
        ),
        NnunetModel(
            id="panther_lesion_candidates",
            name="PANTHER",
            version="hf-6fdd848",
            label="Lesion candidates (PANTHER)",
            description="Lesion candidates anywhere on a CT, as one segment without organ or type. Research use only, non-commercial. It marked something on about 70% of healthy scans in its authors' own test, and no external validation was found.",
            license="Non-commercial: the weights and code are marked Apache-2.0 (Hugging Face jehb4ik/PANTHER-FLARE2026), but were trained on FLARE pan-cancer data under CC BY-NC 4.0",
            modalities=("CT",),
            labels=("lesion_candidates",),
            dataset_labels=("lesion",),
            folds=(0, 1, 2, 3, 4),
            tile_step_size=0.7,
            url="https://huggingface.co/jehb4ik/PANTHER-FLARE2026/resolve/6fdd8480c46bd7b31b037baab0bb357f7716beb6/",
            archive_sha256="",
            # Upstream reads each file in its own voxel order and trained with mirroring on all three axes, so
            # only the axis order matters. This is dcm2niix's order for an axial series.
            axes="LAS",
            mirror=False,
            # The checkpoints' own trainer only changes the epoch count and learning rate, and is code, so it
            # is never fetched or run.
            trainer="nnUNetTrainer",
            header_spacing=True,
            shape_filter=True,
            candidate_scores=True,
            files={
                "dataset.json": "d4378473a4caa6e873673ce3e61021eec277081032b199dbbd4e776e12e0db6d",
                "plans.json": "c77e6e9f871c7048ac802d18799e23147ca2994ba1561e82a81fd36273fdcb25",
                "fold_0/checkpoint_final.pth": "ff1933d21ab5166ad5266663acd985ef995bf0210c049bd6e30da421caa51e04",
                "fold_1/checkpoint_final.pth": "99793e41969868e90796ddd501d4e85384e025437c7fd051eb25aa8334fbd913",
                "fold_2/checkpoint_final.pth": "df43ebc9bd2d60a27c23ef0ee683202dd97720181a0e6c2e4db30efb15f5163c",
                "fold_3/checkpoint_final.pth": "0c845aa37a0a48a623069087defe4d0d21ebbff6e32ccf0943fa1b4c52b06818",
                "fold_4/checkpoint_final.pth": "4c2980c829a194bfa52384b40b6179528ba3f5dae92eabbf81156c9a36ffde26",
            },
        ),
        NnunetModel(
            id="totalspineseg_step1",
            name="TotalSpineSeg step 1",
            version="r20260730",
            label="Spine, first pass (TotalSpineSeg step 1)",
            description="Finds the discs, canal and cord that TotalSpineSeg's second network starts from.",
            license="Code LGPL-3.0 (neuropoly/totalspineseg), which states no separate license for the weights",
            # A helper, so no modality offers it.
            modalities=(),
            labels=(),
            dataset_labels=("disc", "disc_C2_C3", "disc_C7_T1", "disc_T12_L1", "disc_L5_S", "vertebrae", "vertebrae_C1", "canal", "cord"),
            folds=(0,),
            tile_step_size=0.5,
            url="https://github.com/neuropoly/totalspineseg/releases/download/r20260730/Dataset101_TotalSpineSeg_step1_r20260730.zip",
            archive_sha256="781f81e8c94feccd3cef17d819ba5c293b506e9b1f2b106fc5e31b9dd85887b0",
            archive_folder="Dataset101_TotalSpineSeg_step1/nnUNetTrainerDAExtGPU__nnUNetPlans__3d_fullres",
            # The release ships one fold and no final checkpoint.
            checkpoint="checkpoint_best.pth",
            # TotalSpineSeg turns every image to RAS and resamples it to 1 mm itself (scan3d/totalspineseg.py).
            axes="RAS",
            mirror=False,
            # The checkpoint names auglab's trainer, which only changes training; the network is the stock one.
            trainer="nnUNetTrainer",
            files={
                "dataset.json": "e335a8b04a17ac298439409f7584e89e8af4be346434941b4f3225790bdb72fc",
                "plans.json": "eeccf818fbb873eb7f4046a8cebba1fe5db4c3e2c2e1eee8481c67fa50249444",
                "fold_0/checkpoint_best.pth": "174566a0d729639e375b2bcb4d834eaee58f8fc321bcf5302ab652489538aace",
            },
        ),
        NnunetModel(
            id="totalspineseg",
            name="TotalSpineSeg",
            version="r20260730",
            label="Spine (TotalSpineSeg)",
            description="Every vertebra and disc, the spinal cord, the spinal canal and the sacrum on one MRI series of the spine, sagittal or axial, in T1, T2, STIR or T2*, from TotalSpineSeg's two nnU-Nets. Levels are counted from the C2-C3, C7-T1, T12-L1 or L5-S disc, so a series that shows none of them fails, and one that shows neither end of the spine can be numbered a level off. The cord mask is not validated for measuring cord area.",
            license="Code LGPL-3.0 (neuropoly/totalspineseg), which states no separate license for the weights",
            modalities=("MR",),
            labels=(
                "spinal_cord",
                "spinal_canal",
                "vertebrae_C1",
                "vertebrae_C2",
                "vertebrae_C3",
                "vertebrae_C4",
                "vertebrae_C5",
                "vertebrae_C6",
                "vertebrae_C7",
                "vertebrae_T1",
                "vertebrae_T2",
                "vertebrae_T3",
                "vertebrae_T4",
                "vertebrae_T5",
                "vertebrae_T6",
                "vertebrae_T7",
                "vertebrae_T8",
                "vertebrae_T9",
                "vertebrae_T10",
                "vertebrae_T11",
                "vertebrae_T12",
                "vertebrae_L1",
                "vertebrae_L2",
                "vertebrae_L3",
                "vertebrae_L4",
                "vertebrae_L5",
                "vertebrae_L6",
                "sacrum",
                "disc_C2_C3",
                "disc_C3_C4",
                "disc_C4_C5",
                "disc_C5_C6",
                "disc_C6_C7",
                "disc_C7_T1",
                "disc_T1_T2",
                "disc_T2_T3",
                "disc_T3_T4",
                "disc_T4_T5",
                "disc_T5_T6",
                "disc_T6_T7",
                "disc_T7_T8",
                "disc_T8_T9",
                "disc_T9_T10",
                "disc_T10_T11",
                "disc_T11_T12",
                "disc_T12_L1",
                "disc_L1_L2",
                "disc_L2_L3",
                "disc_L3_L4",
                "disc_L4_L5",
                "disc_L5_L6",
                "disc_L5_S",
            ),
            # Upstream's values: cord, canal, C1-C7, T1-T12, L1-L6, sacrum, then each disc by the vertebra above it.
            label_values=(1, 2, *range(11, 18), *range(21, 33), *range(41, 47), 50, *range(63, 68), 71, *range(72, 83), 91, *range(92, 97), 100),
            dataset_labels=(
                "disc",
                "disc_C2_C3",
                "disc_C7_T1",
                "disc_T12_L1",
                "disc_L5_S",
                "vertebrae",
                "vertebrae_O",
                "vertebrae_E",
                "sacrum",
                "canal",
                "cord",
            ),
            folds=(0,),
            tile_step_size=0.5,
            url="https://github.com/neuropoly/totalspineseg/releases/download/r20260730/Dataset102_TotalSpineSeg_step2_r20260730.zip",
            archive_sha256="494c640ab8cb25475bd0fc4338c0931d37079af9dd19403879335c3908c06b46",
            archive_folder="Dataset102_TotalSpineSeg_step2/nnUNetTrainerDAExtGPU__nnUNetPlans__3d_fullres",
            # The release ships one fold and no final checkpoint.
            checkpoint="checkpoint_best.pth",
            # TotalSpineSeg turns every image to RAS and resamples it to 1 mm itself (scan3d/totalspineseg.py).
            axes="RAS",
            mirror=False,
            # The checkpoint names auglab's trainer, which only changes training; the network is the stock one.
            trainer="nnUNetTrainer",
            step1="totalspineseg_step1",
            files={
                "dataset.json": "f3c5a51e14da2f8c4dc169c5471f4bbe287fc3c53b75696faf57f3852bdb6edc",
                "plans.json": "42f771a42e3171bd97509336e3db61b787dd3271d98ef33fcbca3590d0e862fa",
                "fold_0/checkpoint_best.pth": "35fe49c6a8f6b700c9cbb2110985f4ecccc74b74fca630c9c37e5c653578f84c",
            },
        ),
        NnunetModel(
            id="totalsegmentator_6mm",
            name="TotalSegmentator 6 mm",
            version="v2.0.0-weights",
            label="Liver box (TotalSegmentator 6 mm)",
            description="Finds the liver, so OpenPVHV sees only the liver and 20 mm around it.",
            license="Code and weights Apache-2.0 (wasserth/TotalSegmentator)",
            # A helper, so no modality offers it.
            modalities=(),
            # One of its 117 labels.
            labels=("liver",),
            label_values=(5,),
            folds=(0,),
            # TotalSegmentator's step for its whole-body models.
            tile_step_size=0.8,
            url="https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset298_TotalSegmentator_total_6mm_1559subj.zip",
            archive_sha256="b1832acde46c0f76cc9aba599e49e986c21c94e522ade4d920602b227e9d6c63",
            archive_folder="Dataset298_TotalSegmentator_total_6mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres",
            # nnU-Net's reader turned every image to RAS (scan3d/liver_crop.py does the same).
            axes="RAS",
            mirror=False,
            files={
                "dataset.json": "e804e08ad8912e3a6f541741c8c78799d75acbd3f4f3f18ff5f211bbd3da961a",
                "plans.json": "bfd9ab6cfc0e094ced3aff7d7ad23e00e4d50376110b9fdfce0fbca5564c8ca8",
                "fold_0/checkpoint_final.pth": "3489323a4b759506ab46b489eb78b72142f2143aea6e6d828604d754bd7a9270",
            },
        ),
        NnunetModel(
            id="openpvhv",
            name="OpenPVHV",
            version="zenodo-23619753",
            label="Portal and hepatic veins (OpenPVHV)",
            description="The portal veins and the hepatic veins of the liver as two separate masks, on portal venous phase CT only, from OpenPVHV, an nnU-Net trained on 224 scans from two hospitals. A 6 mm TotalSegmentator model finds the liver and crops to it first. The inferior vena cava is not marked, and thin outer branches can be missed. Outside those hospitals it was tested only on healthy liver donors, so tumours and cirrhosis are untested there. Research use only.",
            license="Code and weights Apache-2.0 (Zenodo record 23619753); TotalSegmentator's 6 mm weights Apache-2.0",
            modalities=("CT",),
            labels=("portal_veins", "hepatic_veins"),
            dataset_labels=("portal_vein", "hepatic_vein"),
            folds=("all",),
            tile_step_size=0.5,
            url="https://zenodo.org/records/23619753/files/OpenPVHV_weights.zip",
            archive_sha256="c775a4d054c553d0a40d3c3fff05942dc24561ac5698e8263c885cd31a914b1b",
            archive_folder="Dataset950_HVM_PVHV/nnUNetTrainer__nnUNetPlansScratch__3d_fullres",
            # nnU-Net's reader turned every image to RAS, and the model never mirrors, so this order decides
            # which side of the liver it thinks it sees.
            axes="RAS",
            crop="totalsegmentator_6mm",
            crop_padding={"all": 20.0},
            mirror=False,
            if_empty="This is a failure of the model, not a finding: it does not show that the veins are absent or blocked. Check that the scan is in the portal venous phase and shows the whole liver.",
            files={
                "dataset.json": "484d4019d4d5eb4d14e32279327766971748bad8f943b7c37b4c2d82ddab2b07",
                "plans.json": "bb8e5b65c45774f2a5bd951e9f0c9c022fe30bb2e1c909114099ef1a17faaaa4",
                "fold_all/checkpoint_final.pth": "ad977a08fde429a337b22cdfd54eb7bce87cf66c4e146688b4909740128f9ef5",
            },
        ),
        NnunetModel(
            id="voxtell",
            name="VoxTell",
            version="hf-4e3afba",
            label="Described structures (VoxTell)",
            description="Finds a structure described in words in the whole scan, for AI assist. Its 14,194-phrase bank needs no text encoder.",
            license="Weights CC BY-NC-SA 4.0 (Hugging Face mrokuss/VoxTell); code Apache-2.0",
            modalities=(),
            labels=(),
            folds=(0,),
            tile_step_size=0.5,
            url="https://huggingface.co/mrokuss/VoxTell/resolve/4e3afbac2a8e30b13c5d6e3a76002bff5571bf32/",
            archive_sha256="",
            # VoxTell's reader turns every image to RAS without resampling.
            axes="RAS",
            engine="voxtell",
            files={
                "voxtell_v1.1/plans.json": "d94ce4eeb9ef067eb10a92aad1b7342e568c44cc23f261013632db3c13b2c4fc",
                "voxtell_v1.1/fold_0/checkpoint_final.pth": "f45e61c34c56af7b71711a6de54e8414dbc4cb52441003894f3370ed68d8feaa",
                "embeddings/voxtell_v1.1/labels.json": "62ec29f33bf4a4b32ff565eebb1ec165edc7e2fa1234114bff4e34c32ea5acd8",
                "embeddings/voxtell_v1.1/text_embeddings.npz": "65bdee9bcd4eb58d909d7b38701bf1c65e1dc6e4af6733ae00e152b21997c25a",
            },
        ),
        NnunetModel(
            id="qwen3_embedding_4b",
            name="Qwen3-Embedding-4B",
            version="hf-5cf2132",
            label="Text encoder (Qwen3-Embedding-4B)",
            description="Optional: lets VoxTell read descriptions outside its phrase bank. About 8 GB; runs on the CPU.",
            license="Apache-2.0",
            modalities=(),
            labels=(),
            folds=(),
            tile_step_size=0.0,
            url="https://huggingface.co/Qwen/Qwen3-Embedding-4B/resolve/5cf2132abc99cad020ac570b19d031efec650f2b/",
            archive_sha256="",
            engine="text_encoder",
            files={
                "config.json": "78d2861cbbfd80eee05839200c5a3b7ed64c789f6c1cab4fbb84cc4eae33eaf5",
                "tokenizer.json": "83cdf8c3a34f68862319cb1810ee7b1e2c0a44e0864ae930194ddb76bb7feb8d",
                "tokenizer_config.json": "2f58f4bbd7bbce15d683f525954ef3a92cd82f5e06415a9c513859bf8ab72436",
                "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
                "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
                "model.safetensors.index.json": "9d130c7f24fa1f9a2a7e19fad42c7d6d2d6fea31b180bdf3e8aac1924c26c39a",
                "model-00001-of-00002.safetensors": "e70bfe3c970523fb7ef4eddffed2254ce3f1e7150c3de2af4342de129dd756f8",
                "model-00002-of-00002.safetensors": "ed1b87c8e9eb7e535a1a155e4fd00d9f4dba80e58a6db48a4c9f82cede7079c1",
            },
        ),
        NnunetModel(
            id="disease_foundation",
            name="Disease Foundation",
            version="26a2156-0660a05f",
            label="Findings by organ (Disease Foundation)",
            description="Scores 218 findings in ten abdominal organs on CT and marks where it sees each. Research use only, non-commercial.",
            license="Code and weights CC BY-NC-ND 4.0, non-commercial and no derivatives (GitHub MrGiovanni/DiseaseFoundation, Hugging Face AbdomenAtlas/DiseaseFoundation)",
            modalities=(),
            labels=(),
            folds=(),
            tile_step_size=0.0,
            url="https://huggingface.co/AbdomenAtlas/DiseaseFoundation/resolve/0660a05f7942a4db59cad418ef1138982a3e0d91/",
            archive_sha256="",
            checkpoint="disease_foundation.pt",
            engine="disease_foundation",
            # Its licence allows no changed copy, so its code is fetched as it is, and none of it is in this repository.
            urls={"code": "https://raw.githubusercontent.com/MrGiovanni/DiseaseFoundation/26a215654ce3ba55970377662c5346aed57eeb3d/"},
            files={
                "disease_foundation.pt": "8b76d9ce9c3af8fb1ef7ad89b1f37ab55bb57a4c3a0a8eddae2a70f7ab6a2049",
                "prompt_bank.npz": "28d3755da4cb2a55e6b0988d57cab832d0745944584ef71ee43fec55cc456e2b",
                "code/LICENSE.txt": "662d742b53d1f6e0f7b290c3fc823afe0551073f750bd2d81b3badb35b43db56",
                "code/infer.py": "f52c9831d8b584f02634bf49d9512186fd3c7544d25d93e5bb9764b8a74308eb",
                "code/disease_foundation/backbone.py": "9d2c4525f8aff9ebab042a253d5558bc884325a7f319728bbf0b8f212d3330be",
                "code/disease_foundation/crops.py": "11a3cb099b513c44c4fbfeb8f1252f0f2dfa4875adac95b311150b0d46b13bea",
                "code/disease_foundation/model.py": "befdd5ac2bd66f6314b3d888e8be40c122da6b27005b2fc6455a3394270deabe",
                "code/disease_foundation/preprocess.py": "0dcd527aa07a1a16d652572e958051fcd156503d68227e8362225b86f8657cab",
                "code/disease_foundation/prompts.py": "3a9c2f0f09d58c91a7a4cecafcd746d02571735d3378810c69d2afd972432a9b",
                "code/disease_foundation/segment.py": "27d49a21c5019dce6fac4bf465a336be5aefa5ccf1b30fced3564570a6e24a65",
                "code/prompts/merlin_test.yaml": "cb18d1bac8ec467e58fb59676eb0948a605ad2b0fa6cc33f9eadd0e7b6e03196",
                "code/fits/disease_foundation_ensemble.json": "8922944b12019c6d18808ae8afeb68f46f7248fb79e3c3d337169d66455c4136",
            },
        ),
    )
}


def models_for(modality: str) -> list[NnunetModel]:
    return [model for model in MODELS.values() if modality in model.modalities]


def scorer(task: str | None) -> str | None:
    """The name of the model that scores the pieces of this task's segment, or None."""
    model = MODELS.get(task)
    return model.name if model and model.candidate_scores else None


def required(model: NnunetModel) -> tuple[NnunetModel, ...]:
    """The model and any model it runs first."""
    return (model, *(MODELS[name] for name in (model.skull_strip, model.crop, model.step1) if name))


def model_dir(model: NnunetModel) -> Path:
    default = ROOT / ".runtime" / "segmentation-models"
    return Path(os.environ.get("SCAN3D_SEGMENTATION_MODELS") or default).expanduser().resolve() / f"{model.id}-{model.version}"


def installed(model: NnunetModel) -> bool:
    """File presence only, because the catalog is read often. A run checks the hashes."""
    return all((model_dir(part) / name).is_file() for part in required(model) for name in part.files)


def install_hint(model: NnunetModel) -> str:
    if model.sign_in:
        return (
            f"{model.name} weights are not installed; download them from {model.url} (free sign-in), then run "
            f"scripts/download_segmentation_model.py {model.id} --archive FILE on the workstation"
        )
    return f"{model.name} weights are not installed; run scripts/download_segmentation_model.py {model.id} on the workstation"
