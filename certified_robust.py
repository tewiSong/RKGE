import numpy as np
from scipy.stats import beta, norm


def _binomial_lcb(k: int, n: int, conf: float) -> float:
    """One-sided Clopper–Pearson lower confidence bound."""
    if k == 0:
        return 0.0
    return beta.ppf(1.0 - conf, k, n - k + 1)


@torch.no_grad()
def _get_target_and_competitor(model, h, r, t, args):
    """
    Find the target entity e_T and the strongest competitor e_F for tail prediction
    in the clean model.
    target entity e_T 与 strongest competitor e_F。
    """
    device = model.entity_embedding.device
    nentity = args.nentity

    head_part = torch.LongTensor([[h, r]]).to(device)        # (1,2)
    tail_part = torch.arange(nentity, device=device).view(1, -1)  # (1, E)

    score = model((head_part, tail_part), mode='tail-batch')  # (1, E)
    score = score.view(-1)                                    # (E,)

    sorted_scores, sorted_idx = torch.sort(score, descending=True)

    e_T = int(sorted_idx[0].item())
    # the second highest score entity as the strongest competitor
    e_F = int(sorted_idx[1].item())
    return e_T, e_F


@torch.no_grad()
def certified_radius_for_triple(model, triple, args,
                                sigma: float,
                                n0: int = 1000,
                                conf: float = 0.999):
    """
    对单个 triple (h,r,t) 计算 certified radius CR (tail prediction).
    Simplified version: add noise to the entire entity_embedding and compare e_T and e_F.
    """
    device = model.entity_embedding.device
    h, r, t = map(int, triple)

    e_T, e_F = _get_target_and_competitor(model, h, r, t, args)

    ent_weight = model.entity_embedding
    successes = 0

    for _ in range(n0):
        noise = torch.randn_like(ent_weight) * sigma
        with torch.no_grad():
            ent_noisy = ent_weight + noise

        # compute f(h,r,e_T) and f(h,r,e_F)
        head = torch.LongTensor([[h]]).to(device)
        rel = torch.LongTensor([[r]]).to(device)
        tail = torch.LongTensor([[e_T, e_F]]).to(device)  # (1,2)

        # tail-batch mode (head_part, tail_part)
        head_part = torch.cat([head, rel], dim=1)         # (1,2)
        tail_part = tail                                  # (1,2)

        # temporarily replace entity_embedding
        backup = ent_weight.data.clone()
        model.entity_embedding.data = ent_noisy.data

        score_pair = model((head_part, tail_part), mode='tail-batch')  # (1,2)

        # restore
        model.entity_embedding.data = backup

        s_T = score_pair[0, 0].item()
        s_F = score_pair[0, 1].item()

        if s_T >= s_F:
            successes += 1

    p_L = _binomial_lcb(successes, n0, conf)
    if p_L <= 0.5:
        return 0.0

    CR = sigma * norm.ppf(p_L)
    return float(CR)


def evaluate_certified_robustness(model, test_triples, args,
                                  n_eval: int = 500,
                                  n0: int = 1000,
                                  conf: float = 0.999):
    """
    Compute ACR/σ and CA(0). Only randomly sample n_eval triples for certification to control time.
    """
    model.eval()
    sigma = model.estimate_sigma()

    if n_eval is not None and n_eval < len(test_triples):
        idx = np.random.choice(len(test_triples), size=n_eval, replace=False)
        triples_eval = [test_triples[i] for i in idx]
    else:
        triples_eval = test_triples

    CRs = []
    for i, tri in enumerate(triples_eval):
        CR = certified_radius_for_triple(model, tri, args, sigma=sigma, n0=n0, conf=conf)
        CRs.append(CR)
        if (i + 1) % 50 == 0:
            logging.info(f'Certified {i+1}/{len(triples_eval)} triples')

    CRs = np.array(CRs)
    ACR_over_sigma = (CRs / sigma).mean()
    CA = float((CRs > 0.0).mean())     # CA(0)

    return {
        "ACR/σ": ACR_over_sigma,
        "CA": CA,
        "sigma": sigma,
        "num_triples": len(triples_eval),
    }
