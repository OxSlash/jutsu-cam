from jutsucam.gestures import finger_angle_deg, is_seal_pose


def _hand(x, y, index=True, middle=True, ring=False, pinky=False):
    pts = [(x, y, 0.0)] * 21
    specs = (
        (5, index, -0.03),
        (9, middle, -0.01),
        (13, ring, 0.01),
        (17, pinky, 0.03),
    )
    for base, up, dx in specs:
        pts[base] = (x + dx, y - 0.06, 0.0)
        pts[base + 1] = (x + dx, y - 0.09, 0.0)
        pts[base + 2] = (x + dx, y - (0.12 if up else 0.05), 0.0)
        pts[base + 3] = (x + dx, y - (0.15 if up else 0.03), 0.0)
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


def test_seal_rejected_when_middle_folded():
    hands = [_hand(0.45, 0.55, middle=False), _hand(0.55, 0.55)]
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


def test_seal_rejected_when_extended_fingers_point_down():
    hand = _hand(0.45, 0.55)
    hand[8] = (hand[8][0], 0.75, 0.0)
    hand[12] = (hand[12][0], 0.75, 0.0)
    assert is_seal_pose([hand, _hand(0.55, 0.55)], 0.6) is False


def test_finger_angle_straight_is_180():
    hand = _hand(0.5, 0.5)
    assert abs(finger_angle_deg(hand, 5, 6, 8) - 180.0) < 1e-6


def test_finger_angle_folded_is_small():
    hand = _hand(0.5, 0.5, ring=False)
    assert finger_angle_deg(hand, 13, 14, 16) < 90.0
