import torch
import numpy as np
import torch.nn.functional as F
from IsoScore.IsoScore import *
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import lejepa

univariate_test = lejepa.univariate.EppsPulley(n_points=17)
loss_fn = lejepa.multivariate.SlicingUnivariateTest(
    univariate_test=univariate_test, 
    num_slices=1024
)


# --- OFFICIAL LEJEPA IMPLEMENTATION ---
class EppsPulley(torch.nn.Module):
    """
    Official Epps-Pulley implementation from Balestriero & LeCun (2024).
    Compares empirical characteristic function against a standard normal.
    """
    def __init__(self, t_max: float = 3, n_points: int = 17):
        super().__init__()
        assert n_points % 2 == 1
        self.n_points = n_points
        
        # Linearly spaced positive points for integration
        t = torch.linspace(0, t_max, n_points, dtype=torch.float32)
        self.register_buffer("t", t)
        
        # Integration weights (trapezoidal)
        dt = t_max / (n_points - 1)
        weights = torch.full((n_points,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt  # Half-weight at boundaries
        
        # Precompute target phi (Standard Normal CF: exp(-t^2/2))
        self.register_buffer("phi", self.t.square().mul_(0.5).neg_().exp_())
        self.register_buffer("weights", weights * self.phi)

    def forward(self, x):
        # x shape: (N, K) where K is number of slices
        N = x.size(0)
        # x_t shape: (N, K, n_points)
        x_t = x.unsqueeze(-1) * self.t
        
        # Empirical CF components
        cos_mean = torch.cos(x_t).mean(0) # (K, n_points)
        sin_mean = torch.sin(x_t).mean(0) # (K, n_points)

        # Squared error against standard normal phi
        err = (cos_mean - self.phi).square() + sin_mean.square()

        # Weighted integration across t
        return (err @ self.weights) * N

def run_validation_suite(device):
    print("\n" + "="*50)
    print("RUNNING EPPS-PULLEY VALIDATION SUITE")
    print("="*50)
    
    ep_tester = EppsPulley(t_max=3, n_points=17).to(device)
    N, K = 10000, 1024  
    z_gauss = torch.randn(N, K).to(device)
    score_gauss = ep_tester(z_gauss).mean().item()

    z_unif = (torch.rand(N, K).to(device) - 0.5) * 3.46 
    score_unif = ep_tester(z_unif).mean().item()

    z_scaled = torch.randn(N, K).to(device) * 2.0
    score_scaled = ep_tester(z_scaled).mean().item()
    
    print(f"1. Standard Normal Noise (Ideal): {score_gauss:.4f}")
    print(f"2. Uniform Noise (Shape Error):   {score_unif:.4f}")
    print(f"3. Scaled Normal (Identity Error): {score_scaled:.4f}")
    
    if score_gauss < score_unif and score_gauss < score_scaled:
        print("\nVALIDATION PASSED: Metric correctly identifies Gaussianity.")
    else:
        print("\nVALIDATION FAILED: Check integration or standardization.")
    print("="*50 + "\n")

def compute_all_metrics(embeddings_path, labels_path):
    z_np = np.load(embeddings_path)
    y_np = np.load(labels_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    z = torch.from_numpy(z_np).float().to(device)
    N, D = z.shape

    print(f"--- Starting Audit of {N} samples (Dim: {D}) ---")

    ep_tester = EppsPulley(t_max=3, n_points=17).to(device)
    n_slices = D*4
    proj = torch.randn(D, n_slices).to(device)
    proj = F.normalize(proj, p=2, dim=0)
    
    slices = z @ proj 
    
    ep_val_identity = ep_tester(slices).mean().item()
    
    slices_std = (slices - slices.mean(0)) / (slices.std(0) + 1e-6)
    ep_val_shape = ep_tester(slices_std).mean().item()

    is_val = IsoScore(z_np)

    norm_z = F.normalize(z, p=2, dim=1)
    sub_idx = torch.randperm(N)[:2000]
    cos_mat = norm_z[sub_idx] @ norm_z[sub_idx].T
    mask = ~torch.eye(len(sub_idx), device=device, dtype=torch.bool)
    avg_cos = cos_mat[mask].mean().item()

    z_centered = z - z.mean(0)
    _, S, _ = torch.linalg.svd(z_centered, full_matrices=False)
    p = S / S.sum()
    erank = torch.exp(-torch.sum(p * torch.log(p + 1e-10))).item()

    evals = S.pow(2).cpu().numpy()
    indices = np.arange(1, len(evals) + 1)
    log_idx = np.log(indices[:D//2])
    log_ev = np.log(evals[:D//2])
    slope, _ = np.polyfit(log_idx, log_ev, 1)
    alpha = -slope

    split = int(0.8 * N)
    z_train, z_test = z_np[:split], z_np[split:]
    y_train, y_test = y_np[:split], y_np[split:]

    lp = LogisticRegression(max_iter=500, C=0.1).fit(z_train, y_train)
    acc_lp = accuracy_score(y_test, lp.predict(z_test))

    knn = KNeighborsClassifier(n_neighbors=20, metric='cosine').fit(z_train, y_train)
    acc_knn = accuracy_score(y_test, knn.predict(z_test))
    loss = loss_fn(torch.from_numpy(z_np).float())
    results = {
        "EP (Identity)": ep_val_identity,
        "EP (Shape Only)": ep_val_shape,
        'loss jepa': loss,
        "IsoScore": is_val,
        "Avg Cosine Sim": avg_cos,
        "Effective Rank": erank,
        "Power Law Alpha": alpha,
        "Linear Acc": acc_lp,
        "kNN Acc": acc_knn
    }

    for k, v in results.items():
        print(f"{k}: {v:.4f}")
    
    return results

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_validation_suite(device)
    compute_all_metrics("embeddings_facebook/dinov3-vitl16-pretrain-lvd1689m.npy", "dinov3_s_cifar100_labels.npy")