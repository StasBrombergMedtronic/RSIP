import numpy as np
from pathlib import Path

from monai.metrics import compute_dice
import torch

from src.utils.io import read_nifties
from src.data import TRUE_SEG_INDICES


LABELS = (
    'background',
    'lung_tissue',
    'vesses',
    'airway',
    'lesion',
)

root_agreement_cases = Path('/NAS/Medical/Lungs/mdt_lungs/AgreementTest')
root_orig = Path('/NAS/Medical/Lungs/mdt_lungs/Annotations/real')

binarize = False
if binarize:
    num_classes = 2
else:
    num_classes = len(LABELS)

files = list(root_agreement_cases.glob('./*/Seg.nii.gz'))
all_dices = np.zeros((len(files), num_classes))

for i, f in enumerate(files):
    ann1_path = {TRUE_SEG_INDICES: str(f)}
    ann2_path = {TRUE_SEG_INDICES: str(root_orig / f.relative_to(root_agreement_cases))}
    ann1 = read_nifties(ann1_path)[TRUE_SEG_INDICES].unsqueeze(0)
    ann2 = read_nifties(ann2_path)[TRUE_SEG_INDICES].unsqueeze(0)
    if binarize:
        ann1 = (ann1 > 0).to(ann1.dtype)
        ann2 = (ann2 > 0).to(ann2.dtype)
    dices = compute_dice(ann1, ann2, include_background=True, num_classes=num_classes, ignore_empty=False).numpy()
    all_dices[i] = dices
    
    if not binarize:
        #exclude background and aorta
        dices_wo_bg_and_aorta = dices[0,2:]

    print(f.parent.name)
    print('dice: ', dices.round(3))
    print('dice mean: ', np.mean(dices))
    if not binarize:
        print('dice mean without bg and aorta: ', np.mean(dices_wo_bg_and_aorta))
    print('**********************')

print('mean dice: ', np.mean(all_dices, axis=0).round(3))
print('mean on all labels', np.mean(all_dices), np.mean(all_dices[1:]))