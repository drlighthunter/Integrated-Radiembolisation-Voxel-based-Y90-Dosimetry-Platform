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

from app.backend.core.logic.workflow import (
    decay_factor, activity_at_calibration, therasphere_vial_suggestion,
    sirtex_flex_plan, plan_multi_angiosome, Y90_HALF_LIFE_HOURS
)

class NewWorkflowTests(unittest.TestCase):
    def test_decay_half_life(self):
        self.assertAlmostEqual(decay_factor(Y90_HALF_LIFE_HOURS), 0.5, places=6)
        self.assertAlmostEqual(activity_at_calibration(1.0, Y90_HALF_LIFE_HOURS), 2.0, places=6)

    def test_therasphere_vial_suggestion(self):
        v = therasphere_vial_suggestion(4.1)
        self.assertEqual(v['suggested_vial_gbq'], 4.5)
        self.assertTrue(v['within_standard_range'])

    def test_sirtex_flex_fraction(self):
        p = sirtex_flex_plan(1.2, calibration_gbq=3.0)
        self.assertAlmostEqual(p['fraction_of_vial_percent'], 40.0, places=5)
        self.assertTrue(p['within_single_vial'])

    def test_multi_angiosome_totals(self):
        plan = plan_multi_angiosome([
            {"name":"A","volume_ml":500,"target_dose_gy":120,"lung_shunt_percent":5},
            {"name":"B","volume_ml":300,"target_dose_gy":100,"lung_shunt_percent":5},
        ], default_lung_shunt_percent=5)
        self.assertEqual(len(plan['targets']), 2)
        self.assertGreater(plan['total_admin_activity_gbq'], 0)
        self.assertAlmostEqual(plan['total_admin_activity_mci'], plan['total_admin_activity_gbq']*27.027027027, places=3)
