import os
import json
import math
import numpy as np


MATCH_SCORE = 2
MISMATCH_SCORE = -1
GAP_PENALTY = -2


def needleman_wunsch(seq1: str, seq2: str) -> tuple[str, str, int]:
    """Global pairwise alignment using Needleman-Wunsch dynamic programming."""
    n, m = len(seq1), len(seq2)
    dp = np.zeros((n + 1, m + 1), dtype=int)

    for i in range(1, n + 1):
        dp[i][0] = i * GAP_PENALTY
    for j in range(1, m + 1):
        dp[0][j] = j * GAP_PENALTY

    for i in range(1, n + 1):
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            c2 = seq2[j - 1]
            diag = dp[i - 1][j - 1] + (MATCH_SCORE if c1 == c2 else MISMATCH_SCORE)
            up = dp[i - 1][j] + GAP_PENALTY
            left = dp[i][j - 1] + GAP_PENALTY
            dp[i][j] = max(diag, up, left)


    aln1, aln2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            score_step = MATCH_SCORE if seq1[i - 1] == seq2[j - 1] else MISMATCH_SCORE
            if dp[i][j] == dp[i - 1][j - 1] + score_step:
                aln1.append(seq1[i - 1])
                aln2.append(seq2[j - 1])
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + GAP_PENALTY:
            aln1.append(seq1[i - 1])
            aln2.append("-")
            i -= 1
        else:
            aln1.append("-")
            aln2.append(seq2[j - 1])
            j -= 1

    return "".join(reversed(aln1)), "".join(reversed(aln2)), int(dp[n][m])


def build_msa(sequences: list[str]) -> list[str]:
    """
    Task 2.1: Centre-Star Multiple Sequence Alignment built on our own
    Needleman-Wunsch pairwise aligner. Returns all sequences aligned to equal length.
    """
    k = len(sequences)
    if k <= 1:
        return list(sequences)

    
    scores = np.zeros((k, k), dtype=int)
    pairwise_alns = {}

    for i in range(k):
        for j in range(i + 1, k):
            a1, a2, sc = needleman_wunsch(sequences[i], sequences[j])
            scores[i][j] = scores[j][i] = sc
            pairwise_alns[(i, j)] = (a1, a2)
            pairwise_alns[(j, i)] = (a2, a1)

    center_idx = int(np.argmax(scores.sum(axis=1)))

    
    msa = [sequences[center_idx]]

    for idx in range(k):
        if idx == center_idx:
            continue

        aln_center_new, aln_other_new = pairwise_alns[(center_idx, idx)]
        merged = ["" for _ in range(len(msa) + 1)]
        p_msa = 0
        p_pair = 0

        while p_msa < len(msa[0]) or p_pair < len(aln_center_new):
            c_msa = msa[0][p_msa] if p_msa < len(msa[0]) else None
            c_pair = aln_center_new[p_pair] if p_pair < len(aln_center_new) else None

            if c_msa == "-" and c_pair != "-":
                for r in range(len(msa)):
                    merged[r] += msa[r][p_msa]
                merged[-1] += "-"
                p_msa += 1
            elif c_pair == "-" and c_msa != "-":
                for r in range(len(msa)):
                    merged[r] += "-"
                merged[-1] += aln_other_new[p_pair]
                p_pair += 1
            else:
                for r in range(len(msa)):
                    merged[r] += msa[r][p_msa]
                merged[-1] += aln_other_new[p_pair]
                p_msa += 1
                p_pair += 1

        msa = merged

   
    final_msa = [""] * k
    final_msa[center_idx] = msa[0]
    row_ptr = 1
    for idx in range(k):
        if idx != center_idx:
            final_msa[idx] = msa[row_ptr]
            row_ptr += 1

    return final_msa


def sp_score(alignment: list[str]) -> int:
    """
    Task 2.2: Sum-of-pairs score of an alignment.
    Match +2, Mismatch -1, Gap -2, Gap-Gap 0.
    """
    if not alignment:
        return 0
    total = 0
    num_seqs = len(alignment)
    aln_len = len(alignment[0])

    for col in range(aln_len):
        for i in range(num_seqs):
            for j in range(i + 1, num_seqs):
                c1, c2 = alignment[i][col], alignment[j][col]
                if c1 == "-" and c2 == "-":
                    continue
                elif c1 == "-" or c2 == "-":
                    total += GAP_PENALTY
                elif c1 == c2:
                    total += MATCH_SCORE
                else:
                    total += MISMATCH_SCORE
    return total


def column_entropy(column: list[str] | str) -> float:
    """
    Task 2.3: Shannon entropy of one alignment column in bits, ignoring gaps.
    """
    residues = [c for c in column if c != "-"]
    n = len(residues)
    if n == 0:
        return 0.0

    counts = {}
    for r in residues:
        counts[r] = counts.get(r, 0) + 1

    entropy = 0.0
    for count in counts.values():
        p = count / n
        entropy -= p * math.log2(p)
    return entropy


def conservation_score(alignment: list[str]) -> tuple[float, list[float | None]]:
    """
    Task 2.4: Returns (mean_conservation, per_column_conservation).
    Mean of (log2(20) - entropy) over columns with at most 50% gaps.
    """
    if not alignment:
        return 0.0, []

    max_entropy = math.log2(20)
    num_seqs = len(alignment)
    aln_len = len(alignment[0])

    valid_scores = []
    per_col_scores = []

    for col_idx in range(aln_len):
        col = [alignment[row][col_idx] for row in range(num_seqs)]
        gap_frac = col.count("-") / num_seqs

        if gap_frac <= 0.5:
            score = max_entropy - column_entropy(col)
            valid_scores.append(score)
            per_col_scores.append(round(score, 6))
        else:
            per_col_scores.append(None)

    mean_score = float(np.mean(valid_scores)) if valid_scores else 0.0
    return round(mean_score, 6), per_col_scores


def run_all_families(seed: str = "CASP3"):
    """
    Task 2.5: Runs MSA, SP-score, and conservation score for all 21 families
    and caches the output to data/CASP3_msa_results.json.
    """
    \
    test_sp = sp_score(["GA-TT", "GACTT", "GA-TA"])
    assert test_sp == 14, f"Expected SP=14, got {test_sp}"

    test_ent = column_entropy(["K", "K", "V", "E"])
    assert round(test_ent, 4) == 1.5, f"Expected Entropy=1.5, got {test_ent}"
    print("Lecture verification checks passed (SP=14, Entropy=1.5)!")

   
    dataset_path = os.path.join("data", f"{seed}_dataset.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    results = {}
    proteins = dataset["proteins"]

    for idx, prot in enumerate(proteins, start=1):
        fam = dataset["families"][prot]
        tax_ids = list(fam.keys())
        labels = [f"{prot}_{fam[tid]['species'].replace(' ', '_')}_{fam[tid]['accession']}" for tid in tax_ids]
        seqs = [fam[tid]["sequence"] for tid in tax_ids]

        print(f"[{idx}/21] Aligning {prot} ({len(seqs)} sequences, max len={max(len(s) for s in seqs)})...")
        aligned = build_msa(seqs)
        sp = sp_score(aligned)
        mean_cons, per_col = conservation_score(aligned)

        results[prot] = {
            "labels": labels,
            "aligned_sequences": aligned,
            "alignment_length": len(aligned[0]),
            "num_species": len(seqs),
            "sp_score": sp,
            "mean_conservation": mean_cons,
            "per_column_conservation": per_col
        }
        print(f"       -> Aligned len={len(aligned[0])}, SP={sp}, Mean Conservation={mean_cons:.4f} bits")

    out_path = os.path.join("data", f"{seed}_msa_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSUCCESS! Saved all 21 MSA & conservation results to {out_path}.")


if __name__ == "__main__":
    run_all_families("CASP3")