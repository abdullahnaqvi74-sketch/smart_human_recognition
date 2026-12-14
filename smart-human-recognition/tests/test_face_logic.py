import numpy as np

from shr.face.gallery import FaceGallery, MatchDecision
from shr.face.identity import IdentityResolver, TrackIdentity


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_gallery_three_outcomes(rng):
    a, b = _unit(rng.normal(size=128)), _unit(rng.normal(size=128))
    g = FaceGallery(match_threshold=0.45, review_threshold=0.36, min_margin=0.05)
    g.load([(1, "Ada", a), (2, "Alan", b)])
    assert g.match(a).status == "match" and g.match(a).student_id == 1
    noise = _unit(rng.normal(size=128))
    weak = _unit(0.4 * a + 0.92 * noise)
    assert g.match(weak).status in ("needs_review", "unknown")
    assert g.match(noise).status == "unknown"


def test_gallery_close_second_needs_review(rng):
    a = _unit(rng.normal(size=128))
    twin = _unit(a + 0.01 * rng.normal(size=128))
    g = FaceGallery(0.45, 0.36, min_margin=0.05)
    g.load([(1, "A", a), (2, "Twin", twin)])
    assert g.match(a).status == "needs_review"  # too close to call


def test_empty_gallery_is_unknown():
    assert FaceGallery(0.45, 0.36).match(np.ones(128)).status == "unknown"


def test_identity_needs_repeated_matches():
    r = IdentityResolver(confirmations_required=3, window_s=10, reverify_every_s=30)
    ident = TrackIdentity()
    m = MatchDecision("match", 5, 0.6)
    assert not r.observe(ident, m, 0.0).newly_confirmed and ident.status == "pending"
    assert not r.observe(ident, m, 1.0).newly_confirmed
    assert r.observe(ident, m, 2.0).newly_confirmed and ident.status == "matched" and ident.student_id == 5
    assert not r.needs_check(ident, 10.0) and r.needs_check(ident, 33.0)


def test_identity_review_raised_once():
    r = IdentityResolver(3, 10, 30)
    ident = TrackIdentity()
    d = MatchDecision("needs_review", 5, 0.4)
    flags = [r.observe(ident, d, t).review_needed for t in range(5)]
    assert flags.count(True) == 1 and ident.status == "needs_review"


def test_identity_conflict_goes_to_review():
    r = IdentityResolver(3, 10, 30)
    ident = TrackIdentity()
    for t in range(3):
        r.observe(ident, MatchDecision("match", 1, 0.7), t)
    assert ident.status == "matched"
    other = MatchDecision("match", 2, 0.7)
    r.observe(ident, other, 40)
    assert ident.doubt and r.needs_check(ident, 40.1)
    r.observe(ident, other, 41)
    upd = r.observe(ident, other, 42)
    assert upd.conflict and ident.status == "needs_review" and ident.student_id is None


def test_one_weak_reading_does_not_undo_a_match():
    r = IdentityResolver(3, 10, 30)
    ident = TrackIdentity()
    for t in range(3):
        r.observe(ident, MatchDecision("match", 1, 0.7), t)
    r.observe(ident, MatchDecision("unknown", None, 0.1), 40)
    assert ident.status == "matched" and ident.student_id == 1
