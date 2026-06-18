import torch
import torch.nn.functional as F
import nibabel as nib
import numpy as np
import os

# -----------------------------
# Gaussian kernels and 3D convolution
# -----------------------------
def gaussian_kernel1d(sigma, order=0, radius=None, device='cuda'):
    if radius is None:
        radius = max(int(3 * sigma), 1)
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)

    if order == 0:
        g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    elif order == 1:
        g = -x * torch.exp(-x ** 2 / (2 * sigma ** 2)) / (sigma ** 2)
    elif order == 2:
        g = (x ** 2 / sigma ** 2 - 1) * torch.exp(-x ** 2 / (2 * sigma ** 2)) / (sigma ** 2)
    else:
        raise ValueError("Order must be 0,1,2")
    g = g / (g.abs().sum() + 1e-12)
    return g




def separable_conv3d(img, kx, ky, kz):
    """
    Separable 3D convolution: img [D,H,W], kernels kx,ky,kz 1D
    """
    img = img[None, None, ...]  # add batch & channel

    # Convolve x
    pad_x = kx.numel() // 2
    kx = kx[None, None, :, None, None].float()
    img = F.conv3d(img, kx, padding=(pad_x, 0, 0))

    # Convolve y
    pad_y = ky.numel() // 2
    ky = ky[None, None, None, :, None].float()
    img = F.conv3d(img, ky, padding=(0, pad_y, 0))

    # Convolve z
    pad_z = kz.numel() // 2
    kz = kz[None, None, None, None, :].float()
    img = F.conv3d(img, kz, padding=(0, 0, pad_z))

    return img[0, 0]

def compute_hessian_gpu(img, sigma=1.0, device='cuda'):
    G0 = lambda order: gaussian_kernel1d(sigma, order=order, device=device)
    Dxx = separable_conv3d(img, G0(2), G0(0), G0(0))
    Dyy = separable_conv3d(img, G0(0), G0(2), G0(0))
    Dzz = separable_conv3d(img, G0(0), G0(0), G0(2))
    Dxy = separable_conv3d(img, G0(1), G0(1), G0(0))
    Dxz = separable_conv3d(img, G0(1), G0(0), G0(1))
    Dyz = separable_conv3d(img, G0(0), G0(1), G0(1))
    hessian = torch.stack([Dxx,Dyy,Dzz,Dxy,Dxz,Dyz], dim=0)
    hessian /= sigma**2  # normalize derivatives
    return hessian

# -----------------------------
# Analytic eigenvalues for 3x3 symmetric Hessians
# -----------------------------
def eigenvalues_analytic_3x3(hessian):
    Dxx, Dyy, Dzz, Dxy, Dxz, Dyz = hessian
    p1 = Dxy**2 + Dxz**2 + Dyz**2
    q = (Dxx + Dyy + Dzz) / 3.0
    dx = Dxx - q
    dy = Dyy - q
    dz = Dzz - q
    p2 = dx**2 + dy**2 + dz**2 + 2*p1
    p = torch.sqrt(p2 / 6.0 + 1e-20)  # avoid divide by zero

    Bxx = dx / p
    Byy = dy / p
    Bzz = dz / p
    Bxy = Dxy / p
    Bxz = Dxz / p
    Byz = Dyz / p

    detB = Bxx*Byy*Bzz + 2*Bxy*Bxz*Byz - Bxx*Byz**2 - Byy*Bxz**2 - Bzz*Bxy**2
    r = torch.clamp(detB/2.0, -1.0, 1.0)
    phi = torch.acos(r)/3.0

    eig1 = q + 2*p*torch.cos(phi)
    eig3 = q + 2*p*torch.cos(phi + 2*np.pi/3)
    eig2 = 3*q - eig1 - eig3

    eig_stack = torch.stack([eig1, eig2, eig3], dim=0)
    # ascending by value (not absolute) for bright vessels
    sorted_eigvals, _ = torch.sort(eig_stack, dim=0)
    return sorted_eigvals

# -----------------------------
# Frangi vesselness for bright vessels
# -----------------------------
def frangi_vesselness(eigvals, alpha=0.5, beta=0.5, gamma=0.5):
    l1, l2, l3 = eigvals  # l1 <= l2 <= l3
    eps = 1e-12
    Ra = torch.abs(l2) / (torch.abs(l3)+eps)
    Rb = torch.abs(l1) / torch.sqrt(torch.abs(l2*l3)+eps)
    S  = torch.sqrt(l1**2 + l2**2 + l3**2)
    vesselness = (1 - torch.exp(-Ra**2/(2*alpha**2))) * \
                 torch.exp(-Rb**2/(2*beta**2)) * \
                 (1 - torch.exp(-S**2/(2*gamma**2)))
    # For bright vessels: keep negative λ2, λ3
    vesselness[l2<0] = 0
    vesselness[l3<0] = 0
    return vesselness

# -----------------------------
# Utility helpers
# -----------------------------
def normalize_vesselness(vesselness, eps=1e-12):
    """Normalize a vesselness volume to the [0, 1] range."""
    min_val = torch.min(vesselness)
    max_val = torch.max(vesselness)
    scale = torch.clamp(max_val - min_val, min=eps)
    return (vesselness - min_val) / scale

# -----------------------------
# Full multi-scale Frangi
# -----------------------------


def frangi_multiscale_gpu(img, sigmas=(1.0, 2.0), device=None, black_vesselness=False, invert_output=True, verbose=False):
    """Compute multi-scale Frangi vesselness on GPU."""
    if not torch.is_tensor(img):
        img = torch.tensor(img, dtype=torch.float32)

    device = device or img.device
    img = img.to(device=device, dtype=torch.float32)

    vesselness_multi = torch.zeros_like(img, device=device)

    for sigma in sigmas:
        if verbose:
            print(f"Processing sigma={sigma}")
        H = compute_hessian_gpu(img, sigma=sigma, device=device)
        if black_vesselness:
            H = -H  # invert Hessian for dark vessels
        eigvals = eigenvalues_analytic_3x3(H)
        vesselness = frangi_vesselness(eigvals)
        vesselness_multi = torch.max(vesselness_multi, vesselness)

    if invert_output:
        vesselness_multi = 1 - vesselness_multi

    return normalize_vesselness(vesselness_multi)


def frangi_multiscale_np_wrapper(img_np, sigmas=(1.0, 2.0), invert_output=True, black_vesselness=False, device='cuda'):
    img = torch.tensor(img_np, dtype=torch.float32, device=device)
    img_tensor = frangi_multiscale_gpu(img,
                                       sigmas=sigmas,
                                       device=device,
                                       black_vesselness=black_vesselness,
                                       invert_output=invert_output)
    return img_tensor.cpu().detach().numpy()


if __name__ == "__main__":  # pragma: no cover
    # -----------------------------
    # Example usage
    # -----------------------------
    input_file = "C:/Users/Arie/Desktop/mdt_lungs/nii/case/CT.nii.gz"
    output_file = "C:/Users/Arie/Desktop/mdt_lungs/nii/case/vesselness_torch.nii.gz"
    output_seg_file = "C:/Users/Arie/Desktop/mdt_lungs/nii/case/vesselness_torch_seg.nii.gz"

    img_nii = nib.load(input_file)
    img_np=img_nii.get_fdata()
    vesselness = frangi_multiscale_np_wrapper(img_np)

    nib.save(nib.Nifti1Image(vesselness, img_nii.affine), output_file)
    nib.save(nib.Nifti1Image((vesselness > 0.99).astype('uint8'), img_nii.affine), output_seg_file)

    print(f"Saved final vesselness to {output_file}")
