from detector.engine import GroundedDetector

def test_iou_identical_boxes():
    assert GroundedDetector._iou([0,0,10,10], [0,0,10,10]) == 1.0

def test_iou_disjoint_boxes():
    assert GroundedDetector._iou([0,0,10,10], [20,20,30,30]) == 0.0

def test_iou_degenerate_union():
    assert GroundedDetector._iou([1,1,1,1], [1,1,1,1]) == 0.0

def test_query_normalization_and_deduplication():
    assert GroundedDetector._clean_queries([" Car ", "car", "DOG"]) == ["car", "dog"]
