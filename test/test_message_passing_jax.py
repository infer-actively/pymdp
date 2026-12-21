#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Unit Tests
__author__: Dimitrije Markovic, Conor Heins
"""

import unittest
from functools import partial

import numpy as np
import jax.numpy as jnp
import jax.tree_util as jtu
from jax import vmap, nn
from jax import random as jr

from pymdp.algos import run_vanilla_fpi as fpi_jax
from pymdp.algos import run_factorized_fpi as fpi_jax_factorized
from pymdp.legacy.algos import run_vanilla_fpi as fpi_numpy
from pymdp.algos import run_mmp as mmp_jax
from pymdp.algos import run_vmp as vmp_jax
from pymdp.algos import update_variational_filtering, variational_filtering_step
from pymdp.utils import random_factorized_categorical, random_A_array, random_B_array, make_A_full
from pymdp.legacy import utils

from typing import List, Dict


def test_ovf_reverse_conditionals_are_zero_for_unreachable_states():
    observations = [jnp.array([[[1.0, 0.0]]] * 3)]
    likelihoods = [jnp.full((1, 2), 0.5)]
    transitions = [
        jnp.array([[[[1.0, 1.0], [0.0, 0.0]]], [[[0.5, 0.5], [0.5, 0.5]]]])
    ]
    prior = [jnp.full((1, 2), 0.5)]

    _, _, conditionals = update_variational_filtering(
        observations, likelihoods, transitions, prior, [[]]
    )

    np.testing.assert_allclose(conditionals[0][0, 0], [[0.5, 0.5], [0.0, 0.0]])
    np.testing.assert_allclose(
        conditionals[0][1:, 0].sum(axis=-1), jnp.ones((2, 2))
    )


def test_ovf_normalizes_reverse_conditionals_for_rare_states():
    rare = 1e-24
    transition = jnp.array([[1.0, 1.0], [rare, 3 * rare]])
    _, predicted, conditionals = variational_filtering_step(
        [jnp.array([0.5, 0.5])], [transition], [jnp.zeros(2)], [[0]]
    )

    np.testing.assert_allclose(predicted[0][1], 2 * rare, atol=0)
    np.testing.assert_allclose(conditionals[0][1], [0.25, 0.75])


def make_model_configs(source_seed=0, num_models=3) -> Dict:
    rng_keys = jr.split(jr.PRNGKey(source_seed), num_models)
    num_factors_list = [ jr.randint(key, (1,), 1, 7)[0].item() for key in rng_keys ] # list of total numbers of hidden state factors per model
    num_states_list = [ jr.randint(key, (nf,), 2, 5).tolist() for nf, key in zip(num_factors_list, rng_keys) ]
    num_controls_list = [ jr.randint(key, (nf,), 1, 3).tolist() for nf, key in zip(num_factors_list, rng_keys) ]

    rng_keys = jr.split(rng_keys[-1], num_models)
    num_modalities_list = [ jr.randint(key, (1,), 1, 10)[0].item() for key in rng_keys ]
    num_obs_list = [ jr.randint(key, (nm,), 1, 5).tolist() for nm, key in zip(num_modalities_list, rng_keys) ]

    rng_keys = jr.split(rng_keys[-1], num_models)
    A_deps_list, B_deps_list = [], []
    for nf, nm, model_key in zip(num_factors_list, num_modalities_list, rng_keys):
        modality_keys_model_i = jr.split(model_key, nm)
        num_f_per_modality = [jr.randint(key, shape=(), minval=1, maxval=nf+1).item() for key in modality_keys_model_i] # this is the number of factors that each modality depends on
        A_deps_model_i = [sorted(jr.choice(key, a=nf, shape=(num_f_m,), replace=False).tolist()) for key, num_f_m in zip(modality_keys_model_i, num_f_per_modality)]
        A_deps_list.append(A_deps_model_i)

        factor_keys_model_i = jr.split(modality_keys_model_i[-1], nf)
        num_f_per_factor = [jr.randint(key, shape=(), minval=1, maxval=nf+1).item() for key in factor_keys_model_i] # this is the number of factors that each factor depends on
        B_deps_model_i = [sorted(jr.choice(key, a=nf, shape=(num_f_f,), replace=False).tolist()) for key, num_f_f in zip(factor_keys_model_i, num_f_per_factor)]
        B_deps_list.append(B_deps_model_i)

    return {'nf_list': num_factors_list, 
            'ns_list': num_states_list, 
            'nc_list': num_controls_list,
            'nm_list': num_modalities_list, 
            'no_list': num_obs_list, 
            'A_deps_list': A_deps_list,
            'B_deps_list': B_deps_list
        }
                
class TestMessagePassing(unittest.TestCase):

    def test_fixed_point_iteration(self):
        cfg = {'source_seed': 0,
                'num_models': 3
            }
        gm_params = make_model_configs(**cfg)
        num_states_list, num_obs_list = gm_params['ns_list'], gm_params['no_list']
        keys = jr.split(jr.PRNGKey(42), len(num_states_list)*3).reshape((len(num_states_list), 3, 2))
        for (keys_per_element, num_states, num_obs) in zip(keys, num_states_list, num_obs_list):
            
            # jax arrays
            prior_jax = random_factorized_categorical(keys_per_element[0], num_states)
            A_jax = random_A_array(keys_per_element[1], num_obs, num_states)

            # numpy arrays
            prior = utils.obj_array_from_list(prior_jax)
            A_np = utils.obj_array_from_list(A_jax)

            obs = utils.obj_array(len(num_obs))
            obs_keys = jr.split(keys_per_element[2], len(num_obs))
            for m, obs_dim in enumerate(num_obs):
                obs[m] = utils.onehot(int(jr.randint(obs_keys[m], (), 0, obs_dim)), obs_dim)

            qs_numpy = fpi_numpy(A_np, obs, num_obs, num_states, prior=prior, num_iter=16, dF=1.0, dF_tol=-1.0) # set dF_tol to negative number so numpy version of FPI never stops early due to convergence

            obs = [jnp.array(o_m) for o_m in obs]
            qs_jax = fpi_jax(A_jax, obs, prior_jax, num_iter=16)

            for f, _ in enumerate(qs_jax):
                self.assertTrue(np.allclose(qs_numpy[f], qs_jax[f], atol=1e-4))

    def test_fixed_point_iteration_factorized_fullyconnected(self):
        """
        Test the factorized version of `run_vanilla_fpi`, named `run_factorized_fpi`
        with multiple hidden state factors and multiple observation modalities.
        """
        cfg = {'source_seed': 1,
                'num_models': 3
            }
        gm_params = make_model_configs(**cfg)
        num_states_list, num_obs_list = gm_params['ns_list'], gm_params['no_list']
        keys = jr.split(jr.PRNGKey(43), len(num_states_list)*3).reshape((len(num_states_list), 3, 2))
        for (keys_per_element, num_states, num_obs) in zip(keys, num_states_list, num_obs_list):

            # jax arrays
            prior = random_factorized_categorical(keys_per_element[0], num_states)
            A = random_A_array(keys_per_element[1], num_obs, num_states)

            obs = utils.obj_array(len(num_obs))
            obs_keys = jr.split(keys_per_element[2], len(num_obs))
            for m, obs_dim in enumerate(num_obs):
                obs[m] = utils.onehot(int(jr.randint(obs_keys[m], (), 0, obs_dim)), obs_dim)

            obs = [jnp.array(o_m) for o_m in obs]
            factor_lists = len(num_obs) * [list(range(len(num_states)))]

            qs_jax = fpi_jax(A, obs, prior, num_iter=16)
            qs_jax_factorized = fpi_jax_factorized(A, obs, prior, factor_lists, num_iter=16)

            for f, _ in enumerate(qs_jax):
                self.assertTrue(np.allclose(qs_jax[f], qs_jax_factorized[f], atol=1e-6))

    def test_fixed_point_iteration_factorized_sparsegraph(self):
        """
        Test the factorized version of `run_vanilla_fpi`, named `run_factorized_fpi`
        with multiple hidden state factors and multiple observation modalities, and with sparse conditional dependence relationships between hidden states
        and observation modalities
        """
        cfg = {'source_seed': 3,
                'num_models': 3
            }
        gm_params = make_model_configs(**cfg)

        num_states_list, num_obs_list, A_dependencies_list = gm_params['ns_list'], gm_params['no_list'], gm_params['A_deps_list']
        keys = jr.split(jr.PRNGKey(44), len(num_states_list)*3).reshape((len(num_states_list), 3, 2))
        for (keys_per_element, num_states, num_obs, a_deps_i) in zip(keys, num_states_list, num_obs_list, A_dependencies_list):
            
            prior = random_factorized_categorical(keys_per_element[0], num_states)

            obs = utils.obj_array(len(num_obs))
            obs_keys = jr.split(keys_per_element[2], len(num_obs))
            for m, obs_dim in enumerate(num_obs):
                obs[m] = utils.onehot(int(jr.randint(obs_keys[m], (), 0, obs_dim)), obs_dim)

            A_reduced = random_A_array(keys_per_element[1], num_obs, num_states, A_dependencies=a_deps_i)
            A_full = make_A_full(A_reduced, a_deps_i, num_obs, num_states) # create the full A matrix, where all hidden state factors are represented in the lagging dimensions of each sub-A array
           
            obs_jax = [jnp.array(o_m) for o_m in obs]

            qs_out = fpi_jax_factorized(A_reduced, obs_jax, prior, a_deps_i, num_iter=16)

            qs_validation = fpi_jax(A_full, obs_jax, prior, num_iter=16)

            for qs_f_val, qs_f_out in zip(qs_validation, qs_out):
                self.assertTrue(np.allclose(qs_f_val, qs_f_out))

    def test_marginal_message_passing(self):

        cfg = {'source_seed': 5,
                'num_models': 3
            }
        gm_params = make_model_configs(**cfg)

        num_states_list, num_obs_list, num_controls_list, A_dependencies_list, B_dependencies_list = gm_params['ns_list'], gm_params['no_list'], gm_params['nc_list'], \
                                                                                                     gm_params['A_deps_list'], gm_params['B_deps_list']

        batch_size = 10
        n_timesteps = 4

        for num_states, num_obs, num_controls, A_deps, B_deps in zip(num_states_list, num_obs_list, num_controls_list, A_dependencies_list, B_dependencies_list):

            # create a version of a_deps_i where each sub-list is sorted
            prior = vmap(lambda k: random_factorized_categorical(k, num_states), in_axes=0)(jr.split(jr.PRNGKey(0), batch_size))

            obs = [jr.categorical(key, logits=jnp.zeros(no), shape=(n_timesteps,batch_size)) for no, key in zip(num_obs, jr.split(jr.PRNGKey(1), len(num_obs)))]
            obs = jtu.tree_map(lambda x, no: nn.one_hot(x, num_classes=no), obs, num_obs)

            A = random_A_array(jr.PRNGKey(2), num_obs, num_states, A_dependencies=A_deps)
            A = jtu.tree_map(lambda a: jnp.broadcast_to(a, (batch_size,) + a.shape), A)

            B_sub_shapes = [ [ns for f, ns in enumerate(num_states) if f in b_deps_i] + [nc] for nc, b_deps_i in zip(num_controls, B_deps) ]
            B_sampling_keys = jr.split(jr.PRNGKey(3), len(num_states))
            B = [jr.dirichlet(key, alpha=jnp.ones(ns) / ns, shape=factor_shapes) for ns, factor_shapes, key in zip(num_states, B_sub_shapes, B_sampling_keys)]
            B = jtu.tree_map(lambda b: jnp.moveaxis(b, -2, -1), B) # move u_t to the rightmost axis of the array
            B = jtu.tree_map(lambda b: jnp.moveaxis(b, -2, 0), B) # s_t+1 to the leading dimension of the array
            B = jtu.tree_map(lambda b: jnp.broadcast_to(b, (batch_size,) + b.shape), B)

            # # create a policy-dependent sequence of B matrices, but now we store the sequence dimension (action indices) in the first dimension (0th dimension is still batch dimension)
            policy = []
            key = jr.PRNGKey(11)
            for nc in num_controls:
                key, k = jr.split(key)
                policy.append( jr.choice(k, jnp.arange(nc), shape=(n_timesteps - 1, 1)) )
            
            policy = jnp.concatenate(policy, -1)
            nf = len(B)
            actions_tree = [policy[:, i] for i in range(nf)]
            B_seq = jtu.tree_map(lambda b, a_idx: jnp.moveaxis(b[..., a_idx], -1, 0), B, actions_tree)

            mmp = vmap(
                partial(mmp_jax, num_iter=16, tau=1.0),
                in_axes=(0, 1, 1, 0, None, None)
            )
            qs_out = mmp(A, B_seq, obs, prior, A_deps, B_deps)

            self.assertTrue(qs_out[0].shape[0] == obs[0].shape[1])

    def test_variational_message_passing_with_transition_dependencies(self):
        num_states = [4, 3, 2]
        num_obs = [3, 2]
        num_controls = [2, 2, 2]
        A_dependencies = [[0, 1], [1, 2]]
        B_dependencies = [[0], [0, 1], [1, 2]]
        T = 5

        a_key, b_key, d_key, obs_key, action_key = jr.split(jr.PRNGKey(123), 5)

        A = random_A_array(a_key, num_obs, num_states, A_dependencies=A_dependencies)
        B = random_B_array(b_key, num_states, num_controls, B_dependencies=B_dependencies)
        prior = random_factorized_categorical(d_key, num_states)

        obs_keys = jr.split(obs_key, len(num_obs))
        obs = [
            nn.one_hot(jr.randint(k, shape=(T,), minval=0, maxval=no), no)
            for k, no in zip(obs_keys, num_obs)
        ]

        action_keys = jr.split(action_key, len(num_controls))
        policy = jnp.stack(
            [
                jr.randint(k, shape=(T - 1,), minval=0, maxval=nc)
                for k, nc in zip(action_keys, num_controls)
            ],
            axis=-1,
        )
        B_policy = [
            jnp.moveaxis(b[..., policy[:, f]], -1, 0)
            for f, b in enumerate(B)
        ]

        qs_vmp = vmp_jax(
            A,
            B_policy,
            obs,
            prior,
            A_dependencies,
            B_dependencies,
            num_iter=8,
            tau=1.0,
        )
        qs_mmp = mmp_jax(
            A,
            B_policy,
            obs,
            prior,
            A_dependencies,
            B_dependencies,
            num_iter=8,
            tau=1.0,
        )

        for qs_vmp_f, qs_mmp_f, ns in zip(qs_vmp, qs_mmp, num_states):
            self.assertEqual(qs_vmp_f.shape, (T, ns))
            self.assertEqual(qs_mmp_f.shape, (T, ns))
            self.assertTrue(jnp.all(jnp.isfinite(qs_vmp_f)))
            self.assertTrue(jnp.all(jnp.isfinite(qs_mmp_f)))
            self.assertTrue(jnp.allclose(qs_vmp_f.sum(axis=-1), 1.0, atol=1e-5))
            self.assertTrue(jnp.allclose(qs_mmp_f.sum(axis=-1), 1.0, atol=1e-5))

    # def test_variational_message_passing(self):

    #     num_states = [3]
    #     num_obs = [3]

    #     A = [ jnp.broadcast_to(jnp.array([[0.5, 0.5, 0.], 
    #                                     [0.0,  0.0,  1.], 
    #                                     [0.5, 0.5, 0.]]
    #                                 ), (2, 3, 3) )]

    #     # create two B matrices, one for each action
    #     B_1 = jnp.broadcast_to(jnp.array([[0.0, 0.75, 0.0],
    #                                     [0.0, 0.25, 1.0],
    #                                     [1.0, 0.0, 0.0]]
    #                 ), (2, 3, 3))
        
    #     B_2 = jnp.broadcast_to(jnp.array([[0.0, 0.25, 0.0],
    #                                     [0.0, 0.75, 0.0],
    #                                     [1.0, 0.0, 1.0]]
    #                 ), (2, 3, 3))
        
    #     B = [jnp.stack([B_1, B_2], axis=-1)]

    #     # create a policy-dependent sequence of B matrices

    #     policy = jnp.array([0, 1, 0])
    #     B_policy = jtu.tree_map(lambda b: b[..., policy].transpose(0, 3, 1, 2), B)

    #     # for the single modality, a sequence over time of observations (one hot vectors)
    #     obs = [
    #             jnp.broadcast_to(jnp.array([[1., 0., 0.], 
    #                                         [0., 1., 0.], 
    #                                         [0., 0., 1.],
    #                                         [1., 0., 0.]])[:, None], (4, 2, 3) )
    #                             ]

    #     prior = [jnp.ones((2, 3)) / 3.]

    #     A_dependencies = [list(range(len(num_states))) for _ in range(len(num_obs))]
    #     qs_out = vmp_jax(A, B_policy, obs, prior, A_dependencies, num_iter=16, tau=1.)

    #     self.assertTrue(qs_out[0].shape[0] == obs[0].shape[0])
    
    # def test_vmap_variational_message_passing_across_policies(self):

    #     num_states = [3, 2]
    #     num_obs = [3]

    #     A_tensor = jnp.stack([jnp.array([[0.5, 0.5, 0.], 
    #                                     [0.0,  0.0,  1.], 
    #                                     [0.5, 0.5, 0.]]
    #                                 ), jnp.array([[1./3, 1./3, 1./3], 
    #                                               [1./3, 1./3, 1./3], 
    #                                               [1./3, 1./3, 1./3]]
    #                                 )], axis=-1)

    #     A = [ jnp.broadcast_to(A_tensor, (2, 3, 3, 2)) ]

    #     # create two B matrices, one for each action
    #     B_1 = jnp.broadcast_to(jnp.array([[0.0, 0.75, 0.0],
    #                                     [0.0, 0.25, 1.0],
    #                                     [1.0, 0.0, 0.0]]
    #                 ), (2, 3, 3))
        
    #     B_2 = jnp.broadcast_to(jnp.array([[0.0, 0.25, 0.0],
    #                                     [0.0, 0.75, 0.0],
    #                                     [1.0, 0.0, 1.0]]
    #                 ), (2, 3, 3))
        
    #     B_uncontrollable = jnp.expand_dims(
    #         jnp.broadcast_to(
    #             jnp.array([[1.0, 0.0], [0.0, 1.0]]), (2, 2, 2)
    #         ), 
    #         -1
    #     )

    #     B = [jnp.stack([B_1, B_2], axis=-1), B_uncontrollable]

    #     # create a policy-dependent sequence of B matrices

    #     policy_1 = jnp.array([ [0, 0],
    #                            [1, 0],
    #                            [1, 0] ]
    #                         )

    #     policy_2 = jnp.array([ [1, 0],
    #                            [1, 0],
    #                            [1, 0] ]
    #                         )
        
    #     policy_3 = jnp.array([ [1, 0],
    #                            [0, 0],
    #                            [1, 0] ]
    #                         )
        
    #     all_policies = [policy_1, policy_2, policy_3]
    #     all_policies = list(jnp.stack(all_policies).transpose(2, 0, 1)) # `n_factors` lists, each with matrix of shape `(n_policies, n_time_steps)`

    #     # for the single modality, a sequence over time of observations (one hot vectors)
    #     obs = [jnp.broadcast_to(jnp.array([[1., 0., 0.], 
    #                                        [0., 1., 0.], 
    #                                        [0., 0., 1.],
    #                                        [1., 0., 0.]])[:, None], (4, 2, 3) )]

    #     prior = [jnp.ones((2, 3)) / 3., jnp.ones((2, 2)) / 2.]

    #     A_dependencies = [list(range(len(num_states))) for _ in range(len(num_obs))]

    #     ### First do VMP
    #     def test(action_sequence):
    #         B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(0, 3, 1, 2), B, action_sequence)            
    #         return vmp_jax(A, B_policy, obs, prior, A_dependencies, num_iter=16, tau=1.)
    #     qs_out = vmap(test)(all_policies)
    #     self.assertTrue(qs_out[0].shape[1] == obs[0].shape[0])

    #     ### Then do MMP
    #     def test(action_sequence):
    #         B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(0, 3, 1, 2), B, action_sequence)
    #         return mmp_jax(A, B_policy, obs, prior, A_dependencies, num_iter=16, tau=1.)
    #     qs_out = vmap(test)(all_policies)
    #     self.assertTrue(qs_out[0].shape[1] == obs[0].shape[0])
    
    # def test_variational_message_passing_multiple_modalities_factors(self):

    #     num_states_list = [ 
    #                      [2, 2, 5],
    #                      [2, 2, 2],
    #                      [4, 4]
    #     ]

    #     num_controls_list = [
    #                         [2, 1, 3],
    #                         [2, 1, 2],
    #                         [1, 3]
    #     ]

    #     num_obs_list = [
    #                     [5, 10],
    #                     [4, 3, 2],
    #                     [5, 2, 6, 3]
    #     ]

    #     batch_dim, T = 2, 4 # batch dimension (e.g. number of agents, parallel realizations, etc.) and time steps
    #     n_policies = 3

    #     for (num_states, num_controls, num_obs) in zip(num_states_list, num_controls_list, num_obs_list):

    #         # initialize arrays in numpy
    #         A_numpy = utils.random_A_matrix(num_obs, num_states)
    #         B_numpy = utils.random_B_matrix(num_states, num_controls)

    #         A = []
    #         for mod_i in range(len(num_obs)):
    #             broadcast_shape = (batch_dim,) + tuple(A_numpy[mod_i].shape)
    #             A.append(jnp.broadcast_to(A_numpy[mod_i], broadcast_shape))
            
    #         B = []
    #         for fac_i in range(len(num_states)):
    #             broadcast_shape = (batch_dim,) + tuple(B_numpy[fac_i].shape)
    #             B.append(jnp.broadcast_to(B_numpy[fac_i], broadcast_shape))

    #         prior_numpy = utils.random_single_categorical(num_states)
    #         prior = []
    #         for fac_i in range(len(num_states)):
    #             broadcast_shape = (batch_dim,) + tuple(prior_numpy[fac_i].shape)
    #             prior.append(jnp.broadcast_to(prior_numpy[fac_i], broadcast_shape))

    #         # initialization observation sequences in jax
    #         obs_seq = []
    #         for n_obs in num_obs:
    #             obs_ints = np.random.randint(0, high=n_obs, size=(T,1))
    #             obs_array_mod_i = jnp.broadcast_to(nn.one_hot(obs_ints, num_classes=n_obs), (T, batch_dim, n_obs))
    #             obs_seq.append(obs_array_mod_i)

    #         # create random policies
    #         policies = []
    #         for n_controls in num_controls:
    #             policies.append(jnp.array(np.random.randint(0, high=n_controls, size=(n_policies, T-1))))
            
    #         A_dependencies = [list(range(len(num_states))) for _ in range(len(num_obs))]
    #         ### First do VMP
    #         def test(action_sequence):
    #             B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(0, 3, 1, 2), B, action_sequence)            
    #             return vmp_jax(A, B_policy, obs_seq, prior, A_dependencies, num_iter=16, tau=1.)
    #         qs_out = vmap(test)(policies)
    #         self.assertTrue(qs_out[0].shape[1] == obs_seq[0].shape[0])

    #         ### Then do MMP
    #         def test(action_sequence):
    #             B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(0, 3, 1, 2), B, action_sequence)
    #             return mmp_jax(A, B_policy, obs_seq, prior, A_dependencies, num_iter=16, tau=1.)
    #         qs_out = vmap(test)(policies)
    #         self.assertTrue(qs_out[0].shape[1] == obs_seq[0].shape[0])
    
    # def test_A_dependencies_variational_message_passing(self):
    #     """ Test variational message passing with A dependencies """

    #     num_states_list = [ 
    #                      [2, 2, 5],
    #                      [2, 2, 2],
    #                      [4, 4]
    #     ]

    #     num_controls_list = [
    #                         [2, 1, 3],
    #                         [2, 1, 2],
    #                         [1, 3]
    #     ]

    #     num_obs_list = [
    #                     [5, 10],
    #                     [4, 3, 2],
    #                     [5, 2, 6, 3]
    #     ]

    #     A_dependencies_list = [
    #                         [[0, 1], [1,2]],
    #                         [[0], [1], [2]],
    #                         [[0,1], [1], [0], [1]]
    #     ]

    #     batch_dim, T = 13, 4 # batch dimension (e.g. number of agents, parallel realizations, etc.) and time steps
    #     n_policies = 3

    #     for (num_states, A_dependencies, num_controls, num_obs) in zip(num_states_list, A_dependencies_list, num_controls_list, num_obs_list):
            
    #         A_reduced_numpy = utils.random_A_matrix(num_obs, num_states, A_factor_list=A_dependencies)
    #         A_reduced = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(A_reduced_numpy))
          
    #         A_full_numpy = []
    #         for m, no in enumerate(num_obs):
    #             other_factors = list(set(range(len(num_states))) - set(A_dependencies[m])) # list of the factors that modality `m` does not depend on

    #             # broadcast or tile the reduced A matrix (`A_reduced`) along the dimensions of corresponding to `other_factors`
    #             expanded_dims = [no] + [1 if f in other_factors else ns for (f, ns) in enumerate(num_states)]
    #             tile_dims = [1] + [ns if f in other_factors else 1 for (f, ns) in enumerate(num_states)]
    #             A_full_numpy.append(np.tile(A_reduced_numpy[m].reshape(expanded_dims), tile_dims))
            
    #         A_full = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(A_full_numpy))

    #         B_numpy = utils.random_B_matrix(num_states, num_controls)
    #         B = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(B_numpy))

    #         prior_numpy = utils.random_single_categorical(num_states)
    #         prior = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(prior_numpy))
          
    #         # initialization observation sequences in jax
    #         obs_seq = []
    #         for n_obs in num_obs:
    #             obs_ints = np.random.randint(0, high=n_obs, size=(T,1))
    #             obs_array_mod_i = jnp.broadcast_to(nn.one_hot(obs_ints, num_classes=n_obs), (T, batch_dim, n_obs))
    #             obs_seq.append(obs_array_mod_i)

    #         # create random policies
    #         policies = []
    #         for n_controls in num_controls:
    #             policies.append(jnp.array(np.random.randint(0, high=n_controls, size=(n_policies, T-1))))

    #          ### First do VMP
    #         def test_full(action_sequence):
    #             B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(0, 3, 1, 2), B, action_sequence)
    #             dependencies_fully_connected = [list(range(len(num_states))) for _ in range(len(num_obs))]
    #             return vmp_jax(A_full, B_policy, obs_seq, prior, dependencies_fully_connected, num_iter=16, tau=1.)
            
    #         def test_sparse(action_sequence):
    #             B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(0, 3, 1, 2), B, action_sequence)
    #             return vmp_jax(A_reduced, B_policy, obs_seq, prior, A_dependencies, num_iter=16, tau=1)

    #         qs_full = vmap(test_full)(policies)
    #         qs_reduced = vmap(test_sparse)(policies)

    #         for f in range(len(qs_full)):
    #             self.assertTrue(jnp.allclose(qs_full[f], qs_reduced[f]))

    # def test_B_dependencies_variational_message_passing(self):
    #     """ Test variational message passing with B dependencies """

    #     num_states_list = [ 
    #                      [2, 2, 5],
    #                      [2, 2, 2],
    #                      [4, 4]
    #     ]

    #     num_controls_list = [
    #                         [2, 1, 3],
    #                         [2, 1, 2],
    #                         [1, 3]
    #     ]

    #     num_obs_list = [
    #                     [5, 10],
    #                     [4, 3, 2],
    #                     [5, 2, 6, 3]
    #     ]

    #     A_dependencies_list = [
    #                         [[0, 1], [1,2]],
    #                         [[0], [1], [2]],
    #                         [[0,1], [1], [0], [1]]
    #     ]

    #     batch_dim, T = 13, 4 # batch dimension (e.g. number of agents, parallel realizations, etc.) and time steps
    #     n_policies = 3

    #     for (num_states, A_dependencies, num_controls, num_obs) in zip(num_states_list, A_dependencies_list, num_controls_list, num_obs_list):
            
    #         A_reduced_numpy = utils.random_A_matrix(num_obs, num_states, A_factor_list=A_dependencies)
    #         A_reduced = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(A_reduced_numpy))
          
    #         A_full_numpy = []
    #         for m, no in enumerate(num_obs):
    #             other_factors = list(set(range(len(num_states))) - set(A_dependencies[m])) # list of the factors that modality `m` does not depend on

    #             # broadcast or tile the reduced A matrix (`A_reduced`) along the dimensions of corresponding to `other_factors`
    #             expanded_dims = [no] + [1 if f in other_factors else ns for (f, ns) in enumerate(num_states)]
    #             tile_dims = [1] + [ns if f in other_factors else 1 for (f, ns) in enumerate(num_states)]
    #             A_full_numpy.append(np.tile(A_reduced_numpy[m].reshape(expanded_dims), tile_dims))
            
    #         A_full = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(A_full_numpy))

    #         B_numpy = utils.random_B_matrix(num_states, num_controls)
    #         B = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(B_numpy))

    #         prior_numpy = utils.random_single_categorical(num_states)
    #         prior = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(prior_numpy))
          
    #         # initialization observation sequences in jax
    #         obs_seq = []
    #         for n_obs in num_obs:
    #             obs_ints = np.random.randint(0, high=n_obs, size=(T,1))
    #             obs_array_mod_i = jnp.broadcast_to(nn.one_hot(obs_ints, num_classes=n_obs), (T, batch_dim, n_obs))
    #             obs_seq.append(obs_array_mod_i)

    #         # create random policies
    #         policies = []
    #         for n_controls in num_controls:
    #             policies.append(jnp.array(np.random.randint(0, high=n_controls, size=(n_policies, T-1))))

    #          ### First do VMP
    #         def test_full(action_sequence):
    #             B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(0, 3, 1, 2), B, action_sequence)
    #             dependencies_fully_connected = [list(range(len(num_states))) for _ in range(len(num_obs))]
    #             return vmp_jax(A_full, B_policy, obs_seq, prior, dependencies_fully_connected, num_iter=16, tau=1.)
            
    #         def test_sparse(action_sequence):
    #             B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(0, 3, 1, 2), B, action_sequence)
    #             return vmp_jax(A_reduced, B_policy, obs_seq, prior, A_dependencies, num_iter=16, tau=1)

    #         qs_full = vmap(test_full)(policies)
    #         qs_reduced = vmap(test_sparse)(policies)

    #         for f in range(len(qs_full)):
    #             self.assertTrue(jnp.allclose(qs_full[f], qs_reduced[f]))
    
    # def test_online_variational_filtering(self):
    #     """ Unit test for @dimarkov's implementation of online variational filtering, also where it's conditional on actions (vmapped across policies) """

    #     num_states_list = [ 
    #                 [2, 2, 5],
    #                 [2, 2, 2],
    #                 [4, 4]
    #     ]

    #     num_controls_list = [
    #                         [2, 1, 3],
    #                         [2, 1, 2],
    #                         [1, 3]
    #     ]

    #     num_obs_list = [
    #                     [5, 10],
    #                     [4, 3, 2],
    #                     [5, 2, 6, 3]
    #     ]

    #     A_dependencies_list = [
    #                         [[0, 1], [1, 2]],
    #                         [[0], [1], [2]],
    #                         [[0,1], [1], [0], [1]],
    #     ]

    #     batch_dim, T = 13, 4 # batch dimension (e.g. number of agents, parallel realizations, etc.) and time steps
    #     n_policies = 3

    #     for (num_states, A_dependencies, num_controls, num_obs) in zip(num_states_list, A_dependencies_list, num_controls_list, num_obs_list):
            
    #         A_reduced_numpy = utils.random_A_matrix(num_obs, num_states, A_factor_list=A_dependencies)
    #         A_reduced = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(A_reduced_numpy))
                
    #         A_full_numpy = []
    #         for m, no in enumerate(num_obs):
    #             other_factors = list(set(range(len(num_states))) - set(A_dependencies[m])) # list of the factors that modality `m` does not depend on

    #             # broadcast or tile the reduced A matrix (`A_reduced`) along the dimensions of corresponding to `other_factors`
    #             expanded_dims = [no] + [1 if f in other_factors else ns for (f, ns) in enumerate(num_states)]
    #             tile_dims = [1] + [ns if f in other_factors else 1 for (f, ns) in enumerate(num_states)]
    #             A_full_numpy.append(np.tile(A_reduced_numpy[m].reshape(expanded_dims), tile_dims))
            
    #         A_full = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(A_full_numpy))

    #         B_numpy = utils.random_B_matrix(num_states, num_controls)
    #         B = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(B_numpy))

    #         prior_numpy = utils.random_single_categorical(num_states)
    #         prior = jtu.tree_map(lambda x: jnp.broadcast_to(x, (batch_dim,) + x.shape), list(prior_numpy))
                
    #         # initialization observation sequences in jax
    #         obs_seq = []
    #         for n_obs in num_obs:
    #             obs_ints = np.random.randint(0, high=n_obs, size=(T,1))
    #             obs_array_mod_i = jnp.broadcast_to(nn.one_hot(obs_ints, num_classes=n_obs), (T, batch_dim, n_obs))
    #             obs_seq.append(obs_array_mod_i)

    #         # create random policies
    #         policies = []
    #         for n_controls in num_controls:
    #             policies.append(jnp.array(np.random.randint(0, high=n_controls, size=(n_policies, T-1))))

    #         def test_sparse(action_sequence):
    #             B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(3, 0, 1, 2), B, action_sequence)
    #             qs, ps, qss = ovf_jax(obs_seq, A_reduced, B_policy, prior, A_dependencies)
    #             return qs, ps, qss

    #         qs_pi_sparse, ps_pi_sparse, qss_pi_sparse = vmap(test_sparse)(policies)

    #         for f, (qs, ps, qss) in enumerate(zip(qs_pi_sparse, ps_pi_sparse, qss_pi_sparse)):
    #             self.assertTrue(qs.shape == (n_policies, batch_dim, num_states[f]))
    #             self.assertTrue(ps.shape == (n_policies, batch_dim, num_states[f]))
    #             self.assertTrue(qss.shape == (n_policies, T, batch_dim, num_states[f], num_states[f]))

    #             #Note: qs/ps are of dimension [n_policies x num_agents x dim_state_f] * num_factors
    #             #Note: qss is of dimension [n_policies x time_steps x num_agents x dim_state_f x dim_state_f] * num_factors
            
    #         def test_full(action_sequence):
    #             B_policy = jtu.tree_map(lambda b, a_idx: b[..., a_idx].transpose(3, 0, 1, 2), B, action_sequence)
    #             dependencies_fully_connected = [list(range(len(num_states))) for _ in range(len(num_obs))]
    #             qs, ps, qss = ovf_jax(obs_seq, A_full, B_policy, prior, dependencies_fully_connected)
    #             return qs, ps, qss

    #         qs_pi_full, ps_pi_full, qss_pi_full = vmap(test_full)(policies)

    #         # test that the sparse and fully connected versions of OVF give the same results
    #         for (qs_sparse, ps_sparse, qss_sparse, qs_full, ps_full, qss_full) in zip(qs_pi_sparse, ps_pi_sparse, qss_pi_sparse, qs_pi_full, ps_pi_full, qss_pi_full):
    #             self.assertTrue(np.allclose(qs_sparse, qs_full))
    #             self.assertTrue(np.allclose(ps_sparse, ps_full))
    #             self.assertTrue(np.allclose(qss_sparse, qss_full))

if __name__ == "__main__":
    unittest.main()






    
