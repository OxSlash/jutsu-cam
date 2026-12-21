from jutsucam.gestures import hand_reach_ratios, is_seal_pose


def _hand(x, y, index=True, ring=False, pinky=False):
    pts = [(x, y, 0.0)] * 21
    pts[9] = (x, y - 0.10, 0.0)
    pts[5] = (x - 0.03, y - 0.09, 0.0)
    pts[6] = (x - 0.03, y - (0.17 if index else 0.05), 0.0)
    pts[7] = (x - 0.03, y - (0.22 if index else 0.04), 0.0)
    pts[8] = (x - 0.03, y - (0.27 if index else 0.03), 0.0)
    pts[13] = (x + 0.01, y - 0.09, 0.0)
    pts[16] = (x + 0.01, y - (0.27 if ring else 0.03), 0.0)
    pts[17] = (x + 0.03, y - 0.08, 0.0)
    pts[20] = (x + 0.03, y - (0.26 if pinky else 0.02), 0.0)
    return pts


def test_seal_detected_when_two_hands_close_center():
    hands = [_hand(0.45, 0.55), _hand(0.55, 0.55)]
    assert is_seal_pose(hands, 0.6) is True


def test_no_seal_with_one_hand():
    assert is_seal_pose([_hand(0.5, 0.5)], 0.6) is False


def test_no_seal_when_hands_far_apart():
    hands = [_hand(0.1, 0.5), _hand(0.9, 0.5)]
    assert is_seal_pose(hands, 0.6) is False


def test_no_seal_when_hands_high_in_frame():
    hands = [_hand(0.45, 0.1), _hand(0.55, 0.1)]
    assert is_seal_pose(hands, 0.6) is False


def test_no_seal_with_zero_hands():
    assert is_seal_pose([], 0.6) is False


def test_no_seal_when_one_hand_low_and_other_high():
    hands = [_hand(0.45, 0.55), _hand(0.55, 0.2)]
    assert is_seal_pose(hands, 0.6) is False


def test_seal_at_distance_boundary_is_rejected():
    hands = [_hand(0.5, 0.6), _hand(0.85, 0.6)]
    assert is_seal_pose(hands, 0.6) is False


def test_seal_just_inside_distance_boundary_is_accepted():
    hands = [_hand(0.5, 0.6), _hand(0.84, 0.6)]
    assert is_seal_pose(hands, 0.6) is True


def test_seal_at_height_boundary_is_rejected():
    hands = [_hand(0.45, 0.35), _hand(0.55, 0.35)]
    assert is_seal_pose(hands, 0.6) is False


def test_seal_just_below_height_boundary_is_accepted():
    hands = [_hand(0.45, 0.351), _hand(0.55, 0.351)]
    assert is_seal_pose(hands, 0.6) is True


def test_seal_uses_first_two_hands_when_three_detected():
    hands = [_hand(0.45, 0.55), _hand(0.55, 0.55), _hand(0.9, 0.9)]
    assert is_seal_pose(hands, 0.6) is True


def test_no_seal_when_third_hand_is_the_close_one():
    hands = [_hand(0.1, 0.6), _hand(0.9, 0.6), _hand(0.5, 0.6)]
    assert is_seal_pose(hands, 0.6) is False


def test_seal_detection_ignores_confidence_min():
    hands = [_hand(0.45, 0.55), _hand(0.55, 0.55)]
    assert is_seal_pose(hands, 0.99) is True
    assert is_seal_pose(hands, 0.0) is True


def test_seal_rejected_when_index_folded():
    hands = [_hand(0.45, 0.55, index=False), _hand(0.55, 0.55)]
    assert is_seal_pose(hands, 0.6) is False


def test_seal_rejected_when_ring_extended():
    hands = [_hand(0.45, 0.55, ring=True), _hand(0.55, 0.55)]
    assert is_seal_pose(hands, 0.6) is False


def test_seal_rejected_when_pinky_extended():
    hands = [_hand(0.45, 0.55, pinky=True), _hand(0.55, 0.55)]
    assert is_seal_pose(hands, 0.6) is False


def test_seal_requires_both_hands_shaped():
    hands = [_hand(0.45, 0.55), _hand(0.55, 0.55, index=False)]
    assert is_seal_pose(hands, 0.6) is False


def test_reach_ratios_index_straight_and_ring_folded():
    ratios = hand_reach_ratios(_hand(0.5, 0.5))
    index, ring, pinky = ratios
    assert index > 2.0
    assert ring < 1.0
    assert pinky < 1.0


def test_reach_ratios_ring_extended():
    index, ring, pinky = hand_reach_ratios(_hand(0.5, 0.5, ring=True))
    assert ring > 2.0


def test_seal_accepts_pose_where_middle_finger_is_misread():
    hand = _hand(0.45, 0.55)
    hand[12] = (hand[12][0], 0.40, 0.0)
    assert is_seal_pose([hand, _hand(0.55, 0.55)], 0.6) is True


def test_seal_accepts_single_hand_centered_and_upright():
    assert is_seal_pose([_hand(0.5, 0.7)], 0.6) is True


def test_single_hand_rejected_when_not_centered():
    assert is_seal_pose([_hand(0.1, 0.7)], 0.6) is False
    assert is_seal_pose([_hand(0.9, 0.7)], 0.6) is False


def test_single_hand_rejected_when_high_in_frame():
    assert is_seal_pose([_hand(0.5, 0.4)], 0.6) is False


def test_single_hand_rejected_when_index_folded():
    assert is_seal_pose([_hand(0.5, 0.7, index=False)], 0.6) is False


def test_single_hand_rejected_when_ring_extended():
    assert is_seal_pose([_hand(0.5, 0.7, ring=True)], 0.6) is False


def test_single_hand_rejected_when_index_points_sideways():
    hand = _hand(0.5, 0.7)
    hand[8] = (0.85, 0.66, 0.0)
    assert is_seal_pose([hand], 0.6) is False


def test_no_seal_with_zero_hands_still_false():
    assert is_seal_pose([], 0.6) is False
