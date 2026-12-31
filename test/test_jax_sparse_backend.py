#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Unit Tests
__author__: Conor Heins, Toon Van de Maele, Ozan Catal
"""

import unittest


import numpy as np
import jax.numpy as jnp
import jax.tree_util as jtu
from jax import jit, random as jr

from pymdp.inference import smoothing_ovf
from pymdp import control, utils
from pymdp.legacy.control import construct_policies
from jax.experimental.sparse._base import JAXSparse

from jax.experimental import sparse

from typing import List, Dict

def make_model_configs(source_seed=0, num_models=4) -> Dict:
    """
    This creates a bunch of model configurations (random amounts of num states, num obs, num controls, etc.)
    that will be looped over and used as inputs for each unit test. This is intended to test each function on a variety of
    differently-dimensioned generative models
    """
    ""
    rng_keys = jr.split(jr.PRNGKey(source_seed), num_models)
    num_factors_list = [
        jr.randint(key, (1,), 1, 7)[0].item() for key in rng_keys
    ]  # list of total numbers of hidden state factors per model
    num_states_list = [jr.randint(key, (nf,), 2, 5).tolist() for nf, key in zip(num_factors_list, rng_keys)]
    num_controls_list = [jr.randint(key, (nf,), 1, 3).tolist() for nf, key in zip(num_factors_list, rng_keys)]

    rng_keys = jr.split(rng_keys[-1], num_models)
    num_modalities_list = [jr.randint(key, (1,), 1, 10)[0].item() for key in rng_keys]
    num_obs_list = [jr.randint(key, (nm,), 1, 5).tolist() for nm, key in zip(num_modalities_list, rng_keys)]

    rng_keys = jr.split(rng_keys[-1], num_models)
    A_deps_list, B_deps_list = [], []
    for nf, nm, model_key in zip(num_factors_list, num_modalities_list, rng_keys):
        modality_keys_model_i = jr.split(model_key, nm)
        num_f_per_modality = [
            jr.randint(key, shape=(), minval=1, maxval=nf + 1).item() for key in modality_keys_model_i
        ]  # this is the number of factors that each modality depends on
        A_deps_model_i = [
            sorted(jr.choice(key, a=nf, shape=(num_f_m,), replace=False).tolist())
            for key, num_f_m in zip(modality_keys_model_i, num_f_per_modality)
        ]
        A_deps_list.append(A_deps_model_i)

        factor_keys_model_i = jr.split(modality_keys_model_i[-1], nf)
        num_f_per_factor = [
            jr.randint(key, shape=(), minval=1, maxval=nf + 1).item() for key in factor_keys_model_i
        ]  # this is the number of factors that each factor depends on
        B_deps_model_i = [
            sorted(jr.choice(key, a=nf, shape=(num_f_f,), replace=False).tolist())
            for key, num_f_f in zip(factor_keys_model_i, num_f_per_factor)
        ]
        B_deps_list.append(B_deps_model_i)

    return {
        "nf_list": num_factors_list,
        "ns_list": num_states_list,
        "nc_list": num_controls_list,
        "nm_list": num_modalities_list,
        "no_list": num_obs_list,
        "A_deps_list": A_deps_list,
        "B_deps_list": B_deps_list,
    }


class TestJaxSparseOperations(unittest.TestCase):

    def test_sparse_B_policy_inference_matches_dense_under_jit(self):
        """Sparse and dense `B` give the same policy posterior when jitted."""
        num_states, num_controls = 4, 3
        dense_B = jnp.stack(
            [jnp.roll(0.9 * jnp.eye(num_states), u, axis=0) + 0.1 * jnp.roll(jnp.eye(num_states), u + 1, axis=0)
             for u in range(num_controls)], axis=-1,
        )
        A = [0.8 * jnp.eye(num_states) + 0.2 / num_states]
        C = [jnp.array([0.0, 0.5, 1.0, 3.0])]
        qs = [jnp.array([0.7, 0.2, 0.1, 0.0])]
        E = jnp.ones(num_controls**2) / num_controls**2
        policies = control.construct_policies([num_states], [num_controls], policy_len=2)

        def infer(B):
            q_pi, neg_efe = control.update_posterior_policies(
                policies, qs, A, B, C, E, None, None, [[0]], [[0]]
            )
            return q_pi, neg_efe

        q_pi, neg_efe = jit(infer)([dense_B])
        sparse_q_pi, sparse_neg_efe = jit(infer)([sparse.BCOO.fromdense(dense_B)])

        # the policies must differ, otherwise the comparison is vacuous
        self.assertGreater(float(neg_efe.max() - neg_efe.min()), 0.1)
        np.testing.assert_allclose(sparse_neg_efe, neg_efe, atol=1e-5)
        np.testing.assert_allclose(sparse_q_pi, q_pi, atol=1e-5)

    def test_validate_normalization_accepts_sparse(self):
        good = sparse.BCOO.fromdense(jnp.array([[0.5, 0.0], [0.5, 1.0]]))
        utils.validate_normalization(good, axis=0)
        utils.validate_normalization(sparse.BCOO.fromdense(jnp.array([0.5, 0.5])), axis=0)
        with self.assertRaises(ValueError):
            utils.validate_normalization(sparse.BCOO.fromdense(jnp.array([[0.5, 0.0], [0.5, 0.0]])), axis=0)

    def test_sparse_smoothing(self):
        cfg = {"source_seed": 1, "num_models": 4}
        gm_params = make_model_configs(**cfg)
        num_states_list = gm_params["ns_list"]
        
        num_controls_list = gm_params["nc_list"]

        n_time = 8
        n_batch = 1

        b_keys = jr.split(jr.PRNGKey(42), cfg["num_models"])
        for b_key, num_states, num_controls in zip(b_keys, num_states_list, num_controls_list):

            # Randomly create a B matrix that contains a lot of zeros
            B = utils.random_B_array(b_key, num_states, num_controls)
            # Map all values below the mean to 0 to create a B tensor with zeros
            B = jtu.tree_map(
                lambda x: jnp.array(utils.norm_dist(jnp.clip((x - x.mean()), 0, 1))),
                B,
            )

            # Create a sparse array B
            sparse_B = jtu.tree_map(lambda b: sparse.BCOO.fromdense(b), B)

            # Construct a random list of actions
            policies = construct_policies(num_states, num_controls, policy_len=1)
            acs = [None for _ in range(n_time - 1)]
            for t in range(n_time - 1):
                pol = policies[np.random.randint(len(policies))]
                # Get rid of the policy length index, and insert batch dim
                pol = jnp.expand_dims(pol[0], 0)
                # Broadcast to add in the batch dim
                pol = jnp.broadcast_to(pol, (n_batch, 1, len(num_controls)))
                acs[t] = pol
            action_hist = jnp.concatenate(acs, axis=1)

            # Construct a random list of beliefs
            beliefs = [None for _ in range(len(num_states))]
            for m, ns in enumerate(num_states):
                beliefs[m] = np.random.uniform(0, 1, size=(n_batch, n_time, ns))
                beliefs[m] /= beliefs[m].sum(axis=-1, keepdims=True)
                beliefs[m] = jnp.array(beliefs[m])

            # Take the ith element from the pytree (not testing batched here)
            take_i = lambda pytree, i: jtu.tree_map(lambda leaf: leaf[i], pytree)

            for i in range(n_batch):
                smoothed_beliefs_dense = smoothing_ovf(take_i(beliefs, i), B, action_hist[i])
                dense_marginals, dense_joints = smoothed_beliefs_dense

                # sparse jax version
                smoothed_beliefs_sparse = smoothing_ovf(take_i(beliefs, i), sparse_B, action_hist[i])
                sparse_marginals, sparse_joints = smoothed_beliefs_sparse

                # test equality of marginal distributions from dense and sparse versions of smoothing
                for f, (dense_out, sparse_out) in enumerate(zip(dense_marginals, sparse_marginals)):
                    
                    self.assertTrue(np.allclose(dense_out, sparse_out))

                # test equality of joint distributions from dense and sparse versions of smoothing
                for f, (dense_out, sparse_out) in enumerate(zip(dense_joints, sparse_joints)):

                    # Densify
                    qs_joint_sparse = jnp.array(
                        [j.todense() if isinstance(j, JAXSparse) else j for j in sparse_out]
                    )

                    self.assertTrue(np.allclose(dense_out, qs_joint_sparse))

    def test_sparse_smoothing_with_invalid_actions(self):
        cfg = {"source_seed": 2, "num_models": 3}
        gm_params = make_model_configs(**cfg)
        num_states_list = gm_params["ns_list"]
        num_controls_list = gm_params["nc_list"]

        n_time = 8
        n_batch = 1
        n_invalid = 3

        b_keys = jr.split(jr.PRNGKey(24), cfg["num_models"])
        for b_key, num_states, num_controls in zip(b_keys, num_states_list, num_controls_list):

            # Randomly create a B matrix with zeros so sparse conversion is meaningful.
            B = utils.random_B_array(b_key, num_states, num_controls)
            B = jtu.tree_map(
                lambda x: jnp.array(utils.norm_dist(jnp.clip((x - x.mean()), 0, 1))),
                B,
            )
            sparse_B = jtu.tree_map(lambda b: sparse.BCOO.fromdense(b), B)

            # Construct valid random actions, then pad the first `n_invalid` steps
            # with the window sentinel used by rollout (-1). These should map to
            # identity/no-transition dynamics, not to the last action slice.
            policies = construct_policies(num_states, num_controls, policy_len=1)
            acs = [None for _ in range(n_time - 1)]
            for t in range(n_time - 1):
                pol = policies[np.random.randint(len(policies))]
                pol = jnp.expand_dims(pol[0], 0)
                pol = jnp.broadcast_to(pol, (n_batch, 1, len(num_controls)))
                acs[t] = pol
            action_hist = jnp.concatenate(acs, axis=1)
            if n_invalid > 0:
                action_hist = action_hist.at[:, :n_invalid, :].set(-1)

            beliefs = [None for _ in range(len(num_states))]
            for m, ns in enumerate(num_states):
                leaf = np.random.uniform(0, 1, size=(n_batch, n_time, ns))
                leaf /= leaf.sum(axis=-1, keepdims=True)
                beliefs[m] = jnp.array(leaf)

            take_i = lambda pytree, i: jtu.tree_map(lambda leaf: leaf[i], pytree)

            for i in range(n_batch):
                smoothed_beliefs_dense = smoothing_ovf(take_i(beliefs, i), B, action_hist[i])
                dense_marginals, dense_joints = smoothed_beliefs_dense

                smoothed_beliefs_sparse = smoothing_ovf(take_i(beliefs, i), sparse_B, action_hist[i])
                sparse_marginals, sparse_joints = smoothed_beliefs_sparse

                for f, (dense_out, sparse_out) in enumerate(zip(dense_marginals, sparse_marginals)):
                    self.assertTrue(np.allclose(dense_out, sparse_out))

                for f, (dense_out, sparse_out) in enumerate(zip(dense_joints, sparse_joints)):
                    qs_joint_sparse = jnp.array(
                        [j.todense() if isinstance(j, JAXSparse) else j for j in sparse_out]
                    )
                    self.assertTrue(np.allclose(dense_out, qs_joint_sparse))


if __name__ == "__main__":
    unittest.main()
