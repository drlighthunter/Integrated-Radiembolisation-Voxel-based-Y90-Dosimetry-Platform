import unittest
from app.backend.core.logic.workflow import partition_dose, recommend_activity_for_target_dose, gbq_to_mci, mci_to_gbq


class WorkflowTests(unittest.TestCase):
    def test_partition_basic(self):
        p = partition_dose(1500, 5, 1000, 200, 3.0, 1.05, 1000)
        self.assertAlmostEqual(p['net_activity_mbq'], 1425.0, places=3)
        self.assertAlmostEqual(p['lung_dose_gy'], 3.72525, places=4)
        self.assertGreater(p['tumor_dose_gy'], p['mean_liver_dose_gy'])
        self.assertLess(p['normal_liver_dose_gy'], p['mean_liver_dose_gy'])

    def test_recommend_activity_units(self):
        r = recommend_activity_for_target_dose(120, 1050, 5)
        self.assertAlmostEqual(r['required_admin_activity_mci'], r['required_admin_activity_gbq'] * 27.027027027, places=3)
        self.assertAlmostEqual(r['required_admin_activity_gbq'], r['required_admin_activity_mbq'] / 1000.0, places=6)

    def test_gbq_mci_roundtrip(self):
        self.assertAlmostEqual(mci_to_gbq(gbq_to_mci(2.5)), 2.5, places=6)


if __name__ == '__main__':
    unittest.main()
