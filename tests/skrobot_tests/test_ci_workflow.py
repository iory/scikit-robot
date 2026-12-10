from pathlib import Path
import unittest

import yaml


WORKFLOW = Path(__file__).resolve().parents[2] / '.github' / 'workflows' / 'test.yml'


@unittest.skipUnless(WORKFLOW.exists(), 'run from a source checkout')
class TestCiWorkflow(unittest.TestCase):
    """Branch protection requires only ``ci-summary``.

    A job left out of its ``needs`` could fail without blocking a merge.
    """

    def setUp(self):
        with open(WORKFLOW) as f:
            self.jobs = yaml.safe_load(f)['jobs']

    def test_ci_summary_needs_every_other_job(self):
        others = set(self.jobs) - {'ci-summary'}
        self.assertEqual(set(self.jobs['ci-summary']['needs']), others)

    def test_ci_summary_runs_even_when_a_job_fails(self):
        self.assertEqual(self.jobs['ci-summary']['if'], 'always()')

    def test_every_job_has_a_timeout(self):
        missing = [name for name, job in self.jobs.items()
                   if 'timeout-minutes' not in job]
        self.assertEqual(missing, [])
