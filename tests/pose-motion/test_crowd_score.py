"""Small known-answer checks; optionally verify an actual DanceTrack 0004 trace."""
import json
import os
import unittest
from pathlib import Path

import numpy as np

from crowd_score import identity_metrics, matches, overlap


class CrowdScore(unittest.TestCase):
    def test_switch_with_perfect_boxes(self):
        ref = [(1,), (2,)]
        frames = [(ref, ref, np.eye(2)), (ref, ref[::-1], np.eye(2))]
        result = identity_metrics(frames, 4, 4)
        self.assertEqual(result['idf1_50'], .5)
        self.assertAlmostEqual(result['hota'], np.sqrt(1 / 3), places=4)

    def test_no_predictions(self):
        result = identity_metrics([([(1,)], [], np.empty((1, 0)))], 1, 0)
        self.assertEqual(result['idf1_50'], 0.)
        self.assertEqual(result['hota'], 0.)

    def test_duplicate_penalty(self):
        result = identity_metrics([([(1,)], [(1,), (2,)], np.ones((1, 2)))], 1, 2)
        self.assertEqual(result['idf1_50'], .6667)
        self.assertEqual(result['hota'], .7071)

    @unittest.skipUnless(os.getenv('RTMO_DANCE_0004'), 'Supply Ensemble replay starting at frame 1')
    def test_four_dancers(self):
        trace = json.loads(Path(os.environ['RTMO_DANCE_0004']).read_text())
        boxes = [r['bbox'] for r in trace['results'] if r['image_id'] == 80 and r['score'] > 0]
        # Four reference XYWHs at 1920x1080, converted from MOT to zero-based.
        ref = [[721, 490, 95, 252], [836, 474, 114, 291],
               [974, 507, 140, 289], [1125, 535, 197, 326]]
        self.assertEqual(len(boxes), 4)
        self.assertEqual(len(matches(overlap(ref, boxes), .30)), 4)


if __name__ == '__main__':
    unittest.main()
