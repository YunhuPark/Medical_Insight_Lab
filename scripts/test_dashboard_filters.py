"""Exercise real sidebar actions using shipped data, without external services."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "dashboard.py"


def start():
    app = AppTest.from_file(str(APP)).run(timeout=120)
    assert not app.exception
    return app


def messages(elements):
    return "\n".join(element.value for element in elements)


@pytest.mark.parametrize("types,years,video_type", [
    ([], (2016, 2025), "일반 영상만"),
    (["Medical Pro"], (2016, 2016), "Shorts만"),
])
def test_empty_selection_explains_how_to_recover_without_running_charts(types, years, video_type):
    app = start()
    app.sidebar.multiselect[0].set_value(types)
    app.sidebar.slider[0].set_value(years)
    app.sidebar.radio[0].set_value(video_type).run(timeout=120)
    assert not app.exception
    assert "조건에 맞는 영상이 없습니다" in messages(app.info)
    assert len(app.get("plotly_chart")) == 0
    assert len(app.sidebar.multiselect) == 1


@pytest.mark.parametrize("types,years,video_type", [
    (["Medical Pro"], (2017, 2017), "일반 영상만"),
    (["Medical Pro"], (2018, 2018), "일반 영상만"),
    (["General"], (2020, 2020), "Shorts만"),
])
def test_single_comparison_group_is_not_reported_as_a_statistical_result(types, years, video_type):
    app = start()
    app.sidebar.multiselect[0].set_value(types)
    app.sidebar.slider[0].set_value(years)
    app.sidebar.radio[0].set_value(video_type).run(timeout=120)
    assert not app.exception
    assert "공포 키워드 포함·미포함 영상이 모두 필요" in messages(app.warning)
    assert len(app.get("plotly_chart")) == 0


def test_filters_remain_usable_after_an_empty_selection():
    app = start()
    app.sidebar.multiselect[0].set_value([]).run(timeout=120)
    assert not app.exception
    assert "조건에 맞는 영상이 없습니다" in messages(app.info)
    app.sidebar.multiselect[0].set_value(["General", "Medical Pro"]).run(timeout=120)
    assert not app.exception
    assert len(app.get("plotly_chart")) > 0
    assert "0.65배" in messages(app.markdown)
    assert "p=0.036" in messages(app.markdown)
    assert not app.info or "조건에 맞는 영상이 없습니다" not in messages(app.info)


def test_narrow_selection_with_both_groups_keeps_the_full_sample_psm_snapshot():
    app = start()
    app.sidebar.multiselect[0].set_value(["Medical Pro"])
    app.sidebar.slider[0].set_value((2016, 2016)).run(timeout=120)
    assert not app.exception
    assert len(app.get("plotly_chart")) > 0
    assert "0.65배" in messages(app.markdown)
    assert "p=0.036" in messages(app.markdown)
    assert "전체 데이터" in messages(app.caption)
