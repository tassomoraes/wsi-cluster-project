import numpy as np

def rgb2od(I):
    # evita log(0)
    I = I.astype(np.float32)
    I[I == 0] = 1
    return -np.log(I / 255.0)

def od2rgb(OD):
    I = np.exp(-OD) * 255.0
    I = np.clip(I, 0, 255).astype(np.uint8)
    return I

def _get_stain_matrix(OD, beta=0.15):
    """
    Extrai matriz de coloração (3x2) via SVD.
    """
    # remove fundo (OD baixo)
    OD = OD[np.any(OD > beta, axis=1)]
    if OD.size == 0:
        # fallback besta: identidade nos 2 primeiros eixos
        return np.array([[1, 0],
                         [0, 1],
                         [0, 0]], dtype=np.float32)

    # SVD
    # OD: (N,3) -> Vt: (3,3)
    _, _, Vt = np.linalg.svd(OD, full_matrices=False)
    V = Vt.T  # (3,3)
    HE = V[:, :2]  # (3,2)
    return HE

def macenko_normalize(I, I_ref, beta=0.15):
    """
    I: imagem RGB a normalizar (H, W, 3), uint8 ou float
    I_ref: imagem RGB de referência (H, W, 3)
    """

    # Garante uint8
    I = I.astype(np.uint8)
    I_ref = I_ref.astype(np.uint8)

    # 1. RGB -> OD
    h, w, c = I.shape
    I_flat = I.reshape((-1, 3))
    I_ref_flat = I_ref.reshape((-1, 3))

    OD = rgb2od(I_flat)
    OD_ref = rgb2od(I_ref_flat)

    # 2. Matriz de coloração (3x2) para alvo e referência
    HE = _get_stain_matrix(OD, beta=beta)          # (3,2)
    HE_ref = _get_stain_matrix(OD_ref, beta=beta)  # (3,2)

    # 3. Projeção em HE -> concentrações C (N,2)
    #   OD ≈ C · HEᵀ => C = OD · pinv(HEᵀ)
    C = np.dot(OD, np.linalg.pinv(HE.T))
    C_ref = np.dot(OD_ref, np.linalg.pinv(HE_ref.T))

    # 4. Normaliza intensidades pelos percentis da referência
    for i in range(2):
        max_ref = np.percentile(C_ref[:, i], 99)
        max_cur = np.percentile(C[:, i], 99)
        if max_cur == 0:
            continue
        C[:, i] = C[:, i] * (max_ref / max_cur)

    # 5. Reconstrói OD normalizado com vetores da referência
    OD_norm = np.dot(C, HE_ref.T)

    # 6. OD -> RGB
    I_norm = od2rgb(OD_norm).reshape((h, w, 3))
    return I_norm
