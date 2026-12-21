import pytest

from jutsucam.state import JutsuState, StateMachine


def make_sm():
    return StateMachine(
        hold_ms=600,
        charge_ms=900,
        release_grace_ms=120,
        vanish_ms=800,
        appear_ms=600,
    )


def drive_to_charging(sm):
    sm.update(0, True)
    sm.update(600, True)
    assert sm.state == JutsuState.CHARGING


def drive_to_vanishing(sm):
    drive_to_charging(sm)
    sm.update(1500, True)
    assert sm.state == JutsuState.VANISHING


def drive_to_hidden(sm):
    drive_to_vanishing(sm)
    sm.update(2300, True)
    assert sm.state == JutsuState.HIDDEN


def drive_to_appearing(sm):
    drive_to_hidden(sm)
    sm.update(2400, False)
    sm.update(2500, True)
    sm.update(3100, True)
    assert sm.state == JutsuState.APPEARING


def test_initial_state_is_normal():
    sm = make_sm()
    assert sm.state == JutsuState.NORMAL
    assert sm.progress == 0.0


def test_hold_triggers_charging():
    sm = make_sm()
    sm.update(0, True)
    sm.update(599, True)
    assert sm.state == JutsuState.NORMAL
    sm.update(600, True)
    assert sm.state == JutsuState.CHARGING


def test_hold_restarts_after_seal_drop():
    sm = make_sm()
    sm.update(0, True)
    sm.update(400, False)
    sm.update(500, True)
    sm.update(1099, True)
    assert sm.state == JutsuState.NORMAL
    sm.update(1100, True)
    assert sm.state == JutsuState.CHARGING


def test_release_within_grace_keeps_charging():
    sm = make_sm()
    drive_to_charging(sm)
    sm.update(700, False)
    assert sm.state == JutsuState.CHARGING
    sm.update(720, False)
    assert sm.state == JutsuState.CHARGING


def test_release_beyond_grace_cancels_to_normal():
    sm = make_sm()
    drive_to_charging(sm)
    sm.update(700, False)
    assert sm.state == JutsuState.CHARGING
    sm.update(721, False)
    assert sm.state == JutsuState.NORMAL
    assert sm.progress == 0.0


def test_reseal_within_grace_keeps_charging():
    sm = make_sm()
    drive_to_charging(sm)
    sm.update(700, False)
    sm.update(750, True)
    sm.update(860, False)
    assert sm.state == JutsuState.CHARGING


def test_charge_full_vanishes_while_held():
    sm = make_sm()
    sm.update(0, True)
    sm.update(600, True)
    sm.update(1499, True)
    assert sm.state == JutsuState.CHARGING
    sm.update(1500, True)
    assert sm.state == JutsuState.VANISHING


def test_vanishing_becomes_hidden_after_vanish_ms():
    sm = make_sm()
    drive_to_vanishing(sm)
    sm.update(2299, True)
    assert sm.state == JutsuState.VANISHING
    sm.update(2300, True)
    assert sm.state == JutsuState.HIDDEN


def test_one_shot_requires_release():
    sm = make_sm()
    drive_to_hidden(sm)
    sm.update(5000, True)
    assert sm.state == JutsuState.HIDDEN
    sm.update(5100, False)
    sm.update(5200, True)
    sm.update(5800, True)
    assert sm.state == JutsuState.APPEARING


def test_hidden_hold_before_release_does_not_appear():
    sm = make_sm()
    drive_to_hidden(sm)
    sm.update(4000, True)
    assert sm.state == JutsuState.HIDDEN
    sm.update(4100, False)
    sm.update(4200, True)
    sm.update(4799, True)
    assert sm.state == JutsuState.HIDDEN
    sm.update(4800, True)
    assert sm.state == JutsuState.APPEARING


def test_appearing_returns_to_normal_after_appear_ms():
    sm = make_sm()
    drive_to_appearing(sm)
    sm.update(3699, True)
    assert sm.state == JutsuState.APPEARING
    sm.update(3700, True)
    assert sm.state == JutsuState.NORMAL


def test_normal_after_appearing_requires_fresh_hold():
    sm = make_sm()
    drive_to_appearing(sm)
    sm.update(3700, True)
    assert sm.state == JutsuState.NORMAL
    sm.update(5000, True)
    assert sm.state == JutsuState.NORMAL
    sm.update(5100, False)
    sm.update(5200, True)
    sm.update(5799, True)
    assert sm.state == JutsuState.NORMAL
    sm.update(5800, True)
    assert sm.state == JutsuState.CHARGING


def test_force_normal_from_any_state():
    drivers = (
        lambda sm: None,
        drive_to_charging,
        drive_to_vanishing,
        drive_to_hidden,
        drive_to_appearing,
    )
    for driver in drivers:
        sm = make_sm()
        driver(sm)
        sm.force_normal(9000)
        assert sm.state == JutsuState.NORMAL
        assert sm.progress == 0.0


def test_force_normal_requires_seal_release():
    sm = make_sm()
    drive_to_charging(sm)
    sm.force_normal(700)
    assert sm.state == JutsuState.NORMAL
    sm.update(800, True)
    sm.update(1400, True)
    assert sm.state == JutsuState.NORMAL
    sm.update(1500, False)
    sm.update(1600, True)
    sm.update(2200, True)
    assert sm.state == JutsuState.CHARGING


def test_force_normal_does_not_clear_hidden_state_requirement():
    sm = make_sm()
    drive_to_hidden(sm)
    sm.force_normal(3000)
    assert sm.state == JutsuState.NORMAL
    sm.update(3100, True)
    sm.update(3700, True)
    assert sm.state == JutsuState.NORMAL


def test_cancel_scene_from_hidden_goes_normal():
    sm = make_sm()
    drive_to_hidden(sm)
    sm.cancel_scene(3000)
    assert sm.state == JutsuState.NORMAL
    assert sm.progress == 0.0


def test_cancel_scene_from_vanishing_goes_normal():
    sm = make_sm()
    drive_to_vanishing(sm)
    sm.cancel_scene(2000)
    assert sm.state == JutsuState.NORMAL


def test_cancel_scene_ignored_in_normal_charging_appearing():
    sm = make_sm()
    sm.cancel_scene(0)
    assert sm.state == JutsuState.NORMAL
    drive_to_charging(sm)
    sm.cancel_scene(700)
    assert sm.state == JutsuState.CHARGING
    sm2 = make_sm()
    drive_to_appearing(sm2)
    sm2.cancel_scene(3200)
    assert sm2.state == JutsuState.APPEARING


def test_release_on_vanishing_completion_frame_still_arms_hidden():
    sm = make_sm()
    sm.update(0, True)
    sm.update(600, True)
    sm.update(1500, True)
    sm.update(2300, False)
    assert sm.state == JutsuState.HIDDEN
    sm.update(2400, True)
    sm.update(3000, True)
    assert sm.state == JutsuState.APPEARING


def test_release_on_appearing_completion_frame_allows_fresh_hold():
    sm = make_sm()
    drive_to_appearing(sm)
    sm.update(3700, False)
    assert sm.state == JutsuState.NORMAL
    sm.update(3800, True)
    sm.update(4400, True)
    assert sm.state == JutsuState.CHARGING


def test_hold_spanning_grace_cancels_then_rearms():
    sm = make_sm()
    drive_to_charging(sm)
    sm.update(700, False)
    sm.update(800, False)
    assert sm.state == JutsuState.NORMAL
    sm.update(900, True)
    sm.update(1500, True)
    assert sm.state == JutsuState.CHARGING


def test_cancel_scene_requires_seal_release_before_reappear():
    sm = make_sm()
    drive_to_hidden(sm)
    sm.cancel_scene(3000)
    sm.update(3100, True)
    sm.update(3700, True)
    assert sm.state == JutsuState.NORMAL


def test_progress_in_charging():
    sm = make_sm()
    drive_to_charging(sm)
    assert sm.progress == 0.0
    sm.update(1050, True)
    assert sm.progress == pytest.approx(0.5)
    sm.update(1200, True)
    assert sm.progress == pytest.approx(2 / 3)
    assert 0.0 <= sm.progress <= 1.0


def test_progress_in_vanishing_and_hidden():
    sm = make_sm()
    drive_to_vanishing(sm)
    assert sm.progress == 0.0
    sm.update(1900, True)
    assert sm.progress == pytest.approx(0.5)
    sm.update(2299, True)
    assert 0.0 <= sm.progress <= 1.0
    sm.update(2300, True)
    assert sm.state == JutsuState.HIDDEN
    assert sm.progress == 0.0


def test_progress_in_appearing_and_normal():
    sm = make_sm()
    drive_to_appearing(sm)
    assert sm.progress == 0.0
    sm.update(3400, True)
    assert sm.progress == pytest.approx(0.5)
    sm.update(3700, True)
    assert sm.state == JutsuState.NORMAL
    assert sm.progress == 0.0


def test_update_returns_current_state():
    sm = make_sm()
    assert sm.update(0, True) == JutsuState.NORMAL
    assert sm.update(600, True) == JutsuState.CHARGING
    assert sm.update(1500, True) == JutsuState.VANISHING
    assert sm.update(2300, True) == JutsuState.HIDDEN
    assert sm.update(2400, False) == JutsuState.HIDDEN
    assert sm.update(2500, True) == JutsuState.HIDDEN
    assert sm.update(3100, True) == JutsuState.APPEARING
    assert sm.update(3700, True) == JutsuState.NORMAL
