from jutsucam.gestures import is_seal_pose


def _hand(x, y):
    return [(x, y, 0.0)] * 21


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
