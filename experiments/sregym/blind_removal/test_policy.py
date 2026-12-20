import copy
import unittest

import blind_worker
from observed_config import NAMESPACE, capture, patch_for, proposals


def live_deployment(name="worker", ready=None, memory="128Mi", env=True, strategy="RollingUpdate"):
    container = {"name": name, "resources": {"limits": {"memory": memory}}}
    if ready is not None:
        container["readinessProbe"] = ready
    if env:
        container["env"] = [{"name": "CART_ADDR", "value": "cart:8080"}, {"name": "DB_PASSWORD", "value": "sensitive"}]
    return {"kind": "Deployment", "metadata": {"namespace": NAMESPACE, "name": name, "uid": "deployment-" + name,
                                                "resourceVersion": "51"},
            "spec": {"strategy": {"type": strategy}, "template": {"spec": {"containers": [container]}}}}


class IsolationPolicyTests(unittest.TestCase):
    def test_candidate_discovery_uses_observed_config_and_rank_only(self):
        baseline = capture([live_deployment()])
        live = capture([live_deployment(env=False)])
        rank, component, before, current = proposals(baseline, live, ["frontend", "worker"])[0]
        self.assertEqual((rank, component, before.label, current.value), (2, "worker", "Deployment/worker:container.env.CART_ADDR", None))
        self.assertEqual(patch_for(before, current)[-1]["value"], [{"name": "CART_ADDR", "value": "cart:8080"}])
        self.assertEqual(proposals(baseline, live, ["frontend"]), [])

    def test_strategy_is_restored_alongside_the_actual_faulty_field(self):
        baseline = capture([live_deployment()])
        live = capture([live_deployment(ready={"tcpSocket": {"port": 1000}}, strategy="Recreate")])
        [(_, _, before, current)] = proposals(baseline, live, ["worker"])
        actions = patch_for(before, current)
        self.assertEqual(before.label, "Deployment/worker:container.readinessProbe")
        self.assertEqual([operation["op"] for operation in actions], ["test", "test", "replace", "remove"])

    def test_memory_policy_does_not_overwrite_an_unrelated_resource_difference(self):
        before = live_deployment()
        after = live_deployment(memory="32Mi", strategy="Recreate")
        [(_, _, expected, actual)] = proposals(capture([before]), capture([after]), ["worker"])
        self.assertEqual(expected.label, "Deployment/worker:container.resources.limits.memory")
        self.assertEqual(patch_for(expected, actual)[-1]["value"], {"limits": {"memory": "128Mi"}})
        after["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["cpu"] = "3"
        self.assertEqual(proposals(capture([before]), capture([after]), ["worker"]), [])

    def test_wire_rejects_truth_target_even_inside_a_valid_proposal(self):
        wire = {"stage": "select", "data": {"proposals": [
            {"id": "action-001", "candidate_rank": 2, "component": "worker", "field": "Deployment/worker:container.env.CART_ADDR",
             "evidence": "missing_from_live_configuration"}]}}
        self.assertEqual(blind_worker.request(wire)["schema"]["properties"]["decision"]["enum"], ["abstain", "action-001"])
        hidden = copy.deepcopy(wire)
        hidden["data"]["proposals"][0]["injector_target"] = "forbidden"
        with self.assertRaises(ValueError):
            blind_worker.request(hidden)
        wire["fixture"] = "forbidden"
        with self.assertRaises(ValueError):
            blind_worker.request(wire)

    def test_assessment_schema_excludes_evaluator_results(self):
        data = {"selected_field_verified": True, "business_probes_healthy": True, "deployments_ready": True,
                "healthy_seconds": 300, "required_seconds": 300}
        approved = blind_worker.request({"stage": "assess", "data": data})
        self.assertEqual(approved["data"], data)
        with self.assertRaises(ValueError):
            blind_worker.request({"stage": "assess", "data": data | {"fault_removed_oracle": True}})
