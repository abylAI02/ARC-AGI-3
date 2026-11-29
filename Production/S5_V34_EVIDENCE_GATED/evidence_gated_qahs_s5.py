#!/usr/bin/env python3
"""Evidence-Gated QAHS V3.4 for the S5 16^6 hypothesis space.

V3.4 changes the integration contract. The LLM and QAHS each propose an action,
but QAHS no longer wins by default and the proposals are not blended. Both first
actions are re-scored using the same posterior-supported planning evidence with
no LLM-agreement bonus. The LLM action is executed unless QAHS demonstrates a
configurable evidence advantage large enough to justify an override.

The arbiter uses only agent-visible observations, the learned posterior, and
counterfactual simulations under posterior particles. Hidden ground-truth rules
and the true symbol binding are never used for action selection.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from qahs_s5 import ACTIONS, QAHSV32S5, stable_hash


class EvidenceGatedQAHSV34S5:
    VERSION = "QAHS-V3.4-EVIDENCE-GATED-S5"

    def __init__(self, initial_obs: Mapping[str, Any], seed: int = 1,
                 max_steps: int = 12, particles: int = 384,
                 eval_particles: int = 64, quantum: bool = True,
                 require_quantum: bool = False, qaoa_reps: int = 1,
                 qaoa_shots: int = 256, qaoa_optimizer_maxiter: int = 12,
                 plan_horizon: int = 8, beam_width: int = 48,
                 override_margin: float = 0.08,
                 defer_tie_margin: float = 0.02,
                 qahs_proposal_llm_weight: float = 0.0):
        # Important: the QAHS proposal is generated independently by default.
        # This prevents the LLM proposal from influencing both sides of the
        # comparison. The arbitration step is where the two proposals meet.
        self.qahs = QAHSV32S5(
            initial_obs, seed=seed, max_steps=max_steps, particles=particles,
            eval_particles=eval_particles, quantum=quantum,
            require_quantum=require_quantum, qaoa_reps=qaoa_reps,
            qaoa_shots=qaoa_shots,
            qaoa_optimizer_maxiter=qaoa_optimizer_maxiter,
            plan_horizon=plan_horizon, beam_width=beam_width,
            llm_weight=float(qahs_proposal_llm_weight))
        self.override_margin = max(0.0, float(override_margin))
        self.defer_tie_margin = max(0.0, float(defer_tie_margin))
        self.arbitrations = []

    def _prior_pairs(self, obs: Mapping[str, Any]):
        state_sig = stable_hash({
            'objects': obs.get('objects', []),
            'barriers': obs.get('barriers', []),
            'step': obs.get('step')})
        seen = set()
        for t in self.qahs.history:
            sb = t.get('state_before', {}) or {}
            sig = stable_hash({'objects': sb.get('objects', []),
                               'barriers': sb.get('barriers', []),
                               'step': sb.get('step')})
            seen.add((sig, t.get('action')))
        return state_sig, seen

    def _score_plan_without_llm_bonus(self, plan: Sequence[str],
                                      obs: Mapping[str, Any], evalp) -> Dict[str, Any]:
        """Score a plan using V3.2 mode logic, excluding the LLM agreement term."""
        remaining = max(1, self.qahs.max_steps - int(obs.get('step', 0)))
        mode = self.qahs._mode(remaining)
        m = self.qahs._plan_metrics(tuple(plan), evalp)
        state_sig, seen = self._prior_pairs(obs)
        novelty = 1.0 if (state_sig, plan[0]) not in seen else 0.0
        geom = self.qahs._visible_geometry_progress(obs, plan[0])
        cost = len(plan) / max(1, remaining)
        if mode == 'explore':
            score = (.42*m['information_gain'] + .16*m['goal_progress'] +
                     .08*m['solve_probability'] + .10*novelty + .14*geom -
                     .10*cost)
        elif mode == 'goal_discrimination':
            score = (.31*m['information_gain'] + .25*m['solve_probability'] +
                     .16*m['goal_progress'] + .07*novelty + .10*geom -
                     .12*cost)
        else:
            score = (.52*m['solve_probability'] + .16*m['goal_progress'] +
                     .08*m['information_gain'] + .05*novelty + .07*geom -
                     .12*cost)
        return {
            'score': float(score), 'plan': list(plan), 'planning_mode': mode,
            'solve_probability': float(m['solve_probability']),
            'goal_progress': float(m['goal_progress']),
            'information_gain': float(m['information_gain']),
            'predicted_outcomes': int(m['predicted_outcomes']),
            'novelty': float(novelty), 'visible_geometry_progress': float(geom),
            'cost_penalty': float(cost), 'llm_bonus_used': False,
        }

    def _best_evidence_for_first_action(self, action: str,
                                        obs: Mapping[str, Any]) -> Dict[str, Any]:
        """Find best posterior-supported plan whose first action is `action`.

        The comparison always contains the one-step action. It also includes any
        posterior-plausible solve plans generated by the existing simulator that
        begin with that same action. This allows a first-action decision to be
        judged by useful multi-step continuations without enumerating the full
        action tree.
        """
        pool = self.qahs.last_particles or self.qahs._particle_pool()
        evalp = pool[:min(self.qahs.eval_particles_n, len(pool))]
        remaining = max(1, self.qahs.max_steps - int(obs.get('step', 0)))
        plans = {tuple([action])}
        for p in evalp[:min(10, len(evalp))]:
            plan = self.qahs.sim.search_plan(
                p, self.qahs.history, remaining,
                horizon=self.qahs.plan_horizon,
                beam_width=self.qahs.beam_width)
            if plan and plan[0] == action:
                plans.add(tuple(plan))
        scored = [self._score_plan_without_llm_bonus(p, obs, evalp) for p in plans]
        scored.sort(key=lambda r: (-r['score'], len(r['plan']), tuple(r['plan'])))
        best = scored[0]
        best['candidate_plan_count_for_action'] = len(scored)
        best['evaluated_particles'] = len(evalp)
        return best

    def act(self, obs: Mapping[str, Any], llm: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
        llm_action = str(llm.get('selected_action', 'UP')).upper()
        if llm_action not in ACTIONS:
            llm_action = 'UP'

        # Generate QAHS's own proposal independently. Do not apply the LLM prior
        # before this step and do not use an LLM action bonus by default.
        qahs_action, qahs_rec = self.qahs.choose_action(obs, llm_action)

        if qahs_action == llm_action:
            llm_ev = self._best_evidence_for_first_action(llm_action, obs)
            qahs_ev = copy.deepcopy(llm_ev)
            decision = 'agreement'
            selected = llm_action
            advantage = 0.0
        else:
            llm_ev = self._best_evidence_for_first_action(llm_action, obs)
            qahs_ev = self._best_evidence_for_first_action(qahs_action, obs)
            advantage = qahs_ev['score'] - llm_ev['score']

            # Conservative arbitration: LLM is the default. QAHS has to earn an
            # override by exceeding the LLM evidence score by override_margin.
            if advantage >= self.override_margin:
                decision = 'qahs_override'
                selected = qahs_action
            else:
                decision = 'llm_defer'
                selected = llm_action

        if selected not in ACTIONS:
            selected = llm_action

        rec = {
            'version': self.VERSION,
            'selected_action': selected,
            'decision': decision,
            'llm_action': llm_action,
            'qahs_action': qahs_action,
            'llm_evidence': llm_ev,
            'qahs_evidence': qahs_ev,
            'qahs_advantage': float(advantage),
            'override_margin': self.override_margin,
            'defer_tie_margin': self.defer_tie_margin,
            'qahs': qahs_rec,
            'arbitration': {
                'policy': 'LLM default; QAHS overrides only with sufficient evidence advantage',
                'same_scoring_function_for_both_actions': True,
                'llm_agreement_bonus_used_in_arbitration': False,
                'llm_self_confidence_used_in_arbitration': False,
                'active_hidden_world_used': False,
                'true_symbol_mapping_used': False,
            }
        }
        self.arbitrations.append(rec)
        return selected, rec

    def observe_result(self, action: str, delta: Mapping[str, Any],
                       after_obs: Mapping[str, Any], before_obs: Mapping[str, Any]):
        return self.qahs.observe_result(action, delta, after_obs, before_obs)

    def export_transfer_state(self):
        return self.qahs.export_transfer_state()

    def import_transfer_state(self, state, strength=0.65):
        return self.qahs.import_transfer_state(state, strength)

    def telemetry(self):
        base = self.qahs.telemetry()
        counts = {k: sum(1 for r in self.arbitrations if r.get('decision') == k)
                  for k in ('agreement', 'llm_defer', 'qahs_override')}
        disagreements = counts['llm_defer'] + counts['qahs_override']
        base['version'] = self.VERSION
        base['evidence_gated_arbitration'] = {
            'counts': counts,
            'total_decisions': len(self.arbitrations),
            'disagreements': disagreements,
            'override_rate_on_disagreement': (
                counts['qahs_override'] / disagreements if disagreements else 0.0),
            'llm_defer_rate_on_disagreement': (
                counts['llm_defer'] / disagreements if disagreements else 0.0),
            'override_margin': self.override_margin,
            'arbitrations': self.arbitrations,
        }
        return base
