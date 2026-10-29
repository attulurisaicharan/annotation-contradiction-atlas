"""
Unit tests for evidence-aware contradiction scoring, priority thresholds, and safeguards.
"""
import pytest
from services.contradiction_scoring import ContradictionScorer


@pytest.fixture
def scorer():
    return ContradictionScorer()


def test_congruent_canonical_kinase(scorer):
    # Canonical EGFR-like profile
    emb_res = {"anomaly_score": 0.12, "is_outlier": False, "knn_distance": 0.15}
    sim_res = {"anomaly_score": 0.10, "label_concordant": True, "best_identity": 0.95}
    feat_res = {"anomaly_score": 0.0, "canonical_count": 3, "variant_count": 0, "absent_count": 0, "summary": "All motifs present."}
    prov_res = {"provenance_penalty": 0.05, "overall_category": "EXPERIMENTAL", "summary": "Direct experimental."}

    res = scorer.compute_review_priority(emb_res, sim_res, feat_res, prov_res)
    assert res["review_priority"] == "LOW"
    assert res["contradiction_score"] < 0.40
    assert "Congruent" in res["finding_category"]


def test_broken_catalytic_motifs_triggers_high_priority(scorer):
    # Broken motifs + computational provenance
    emb_res = {"anomaly_score": 0.65, "is_outlier": True, "knn_distance": 0.62}
    sim_res = {"anomaly_score": 0.60, "label_concordant": False, "best_identity": 0.30}
    feat_res = {"anomaly_score": 0.90, "canonical_count": 0, "variant_count": 0, "absent_count": 3, "summary": "Missing core motifs."}
    prov_res = {"provenance_penalty": 0.85, "overall_category": "COMPUTATIONAL_UNREVIEWED", "summary": "Unreviewed rule."}

    res = scorer.compute_review_priority(emb_res, sim_res, feat_res, prov_res)
    assert res["review_priority"] == "HIGH"
    assert res["contradiction_score"] >= 0.65
    assert "Potential functional annotation inconsistency" in res["finding_category"]
    assert "Missing catalytic motif" in res["contradictory_signals"]


def test_safeguard_low_provenance_alone_cannot_trigger_high(scorer):
    # Canonical sequence & embedding, but only computational annotation
    emb_res = {"anomaly_score": 0.15, "is_outlier": False}
    sim_res = {"anomaly_score": 0.15, "label_concordant": True, "best_identity": 0.85}
    feat_res = {"anomaly_score": 0.05, "canonical_count": 3, "variant_count": 0, "absent_count": 0}
    prov_res = {"provenance_penalty": 0.95, "overall_category": "COMPUTATIONAL_UNREVIEWED"}

    res = scorer.compute_review_priority(emb_res, sim_res, feat_res, prov_res)
    # Must NOT be HIGH
    assert res["review_priority"] != "HIGH"
    assert res["contradiction_score"] < 0.65


def test_pseudokinase_exception_classification(scorer):
    # VRK3-like pseudokinase
    emb_res = {"anomaly_score": 0.50, "is_outlier": False}
    sim_res = {"anomaly_score": 0.45, "label_concordant": True, "best_identity": 0.50}
    feat_res = {"anomaly_score": 0.40, "canonical_count": 2, "variant_count": 1, "absent_count": 0, "summary": "Variant HRD (HGN)."}
    prov_res = {"provenance_penalty": 0.20, "overall_category": "EXPERIMENTAL"}
    prot_info = {"protein_name": "Inactive serine/threonine-protein kinase VRK3"}

    res = scorer.compute_review_priority(emb_res, sim_res, feat_res, prov_res, protein_info=prot_info)
    assert "Pseudokinase" in res["finding_category"] or "Biological exception" in res["finding_category"]


def test_egfr_scoring_and_scientific_consistency(scorer):
    """
    Verifies that for a canonical, experimentally verified kinase like EGFR (P00533),
    an elevated sequence dissimilarity score (0.965) against a sparse reference panel
    does not inappropriately trigger MODERATE or HIGH review priority.
    The composite contradiction score remains approximately 0.2625 (LOW priority).
    """
    # Exact component scores for P00533 (EGFR)
    emb_res = {
        "anomaly_score": 0.0356,
        "is_outlier": False,
        "knn_distance": 0.030,
    }
    # Nearest panel reference was MAST3 (Identity: 3.5%, Serine/threonine kinase)
    sim_res = {
        "anomaly_score": 0.9649,
        "best_identity": 0.0351,
        "best_coverage": 0.924,
        "label_concordant": False,  # Tyrosine vs Serine/threonine mismatch
        "best_reference_accession": "O60307",
        "reference_label": "Serine/threonine kinase that phosphorylates ARPP19 at 'Ser-62'",
    }
    # All 3 canonical motifs intact
    feat_res = {
        "anomaly_score": 0.0,
        "canonical_count": 3,
        "variant_count": 0,
        "absent_count": 0,
        "summary": "All 3 motifs canonical: VAIK (742-745), HRD (805-807), DFG (855-857)",
    }
    # Swiss-Prot reviewed entry with direct experimental PubMed evidence
    prov_res = {
        "provenance_penalty": 0.0,
        "overall_category": "EXPERIMENTAL",
        "summary": "Reviewed entry (Swiss-Prot). Supported by direct experimental evidence.",
    }
    prot_info = {
        "accession": "P00533",
        "protein_name": "Epidermal growth factor receptor",
        "gene_name": "EGFR",
    }

    res = scorer.compute_review_priority(emb_res, sim_res, feat_res, prov_res, protein_info=prot_info)

    # 1. Calculation verification:
    # sim_score with discordance penalty = min(1.0, 0.9649 + 0.20) = 1.0
    # raw_score = 0.35 * 0.0356 + 0.25 * 1.0 + 0.25 * 0.0 + 0.15 * 0.0 = 0.01246 + 0.25 = 0.2625
    assert res["contradiction_score"] == pytest.approx(0.2625, abs=1e-3)

    # 2. Review priority must be LOW
    assert res["review_priority"] == "LOW"

    # 3. Finding category must reflect Congruent / Low priority
    assert "Congruent" in res["finding_category"]

    # 4. Verify against actual DB record for P00533
    from database.connection import get_db_session
    from database.models import Protein, ReviewFlag
    from sqlalchemy.orm import joinedload

    with get_db_session() as session:
        egfr = session.query(Protein).options(
            joinedload(Protein.review_flags)
        ).filter(Protein.accession == "P00533").first()

        assert egfr is not None
        assert len(egfr.review_flags) > 0
        db_flag = egfr.review_flags[0]
        assert db_flag.review_priority == "LOW"
        assert db_flag.contradiction_score == pytest.approx(0.2625, abs=1e-3)

