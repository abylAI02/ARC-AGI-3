import json
import types

from evidence_gated_qahs_s5 import EvidenceGatedQAHSV34S5
import stronger_ai as sa


def make_obs(seed=777):
    w=sa.WorldModel(0,0,0,0,0,0)
    env=sa.ScaledARCEnv(w,seed=seed,max_steps=12)
    raw=env.reset(); b=sa.make_visual_binding(seed)
    return sa.agent_view(raw,b)


def install_fake_scores(agent, scores):
    def fake(self, action, obs):
        return {'score':scores[action],'plan':[action],'planning_mode':'explore',
                'solve_probability':0.0,'goal_progress':0.0,'information_gain':0.0,
                'predicted_outcomes':1,'novelty':1.0,'visible_geometry_progress':0.0,
                'cost_penalty':0.0,'llm_bonus_used':False,
                'candidate_plan_count_for_action':1,'evaluated_particles':1}
    agent._best_evidence_for_first_action=types.MethodType(fake,agent)


def install_qahs_action(agent, action):
    def fake(obs,llm_action):
        return action, {'selected_action':action,'planning_mode':'explore','utility':0.5}
    agent.qahs.choose_action=fake


def test_agreement():
    obs=make_obs(); a=EvidenceGatedQAHSV34S5(obs,quantum=False)
    install_qahs_action(a,'RIGHT'); install_fake_scores(a,{'RIGHT':0.5})
    sel,rec=a.act(obs,{'selected_action':'RIGHT'})
    assert sel=='RIGHT' and rec['decision']=='agreement'


def test_llm_wins_when_better():
    obs=make_obs(); a=EvidenceGatedQAHSV34S5(obs,quantum=False,override_margin=.08)
    install_qahs_action(a,'DOWN'); install_fake_scores(a,{'RIGHT':.70,'DOWN':.50})
    sel,rec=a.act(obs,{'selected_action':'RIGHT'})
    assert sel=='RIGHT' and rec['decision']=='llm_defer' and rec['qahs_advantage']<0


def test_llm_wins_near_tie():
    obs=make_obs(); a=EvidenceGatedQAHSV34S5(obs,quantum=False,override_margin=.08)
    install_qahs_action(a,'DOWN'); install_fake_scores(a,{'RIGHT':.50,'DOWN':.55})
    sel,rec=a.act(obs,{'selected_action':'RIGHT'})
    assert sel=='RIGHT' and rec['decision']=='llm_defer'


def test_qahs_must_earn_override():
    obs=make_obs(); a=EvidenceGatedQAHSV34S5(obs,quantum=False,override_margin=.08)
    install_qahs_action(a,'DOWN'); install_fake_scores(a,{'RIGHT':.50,'DOWN':.61})
    sel,rec=a.act(obs,{'selected_action':'RIGHT'})
    assert sel=='DOWN' and rec['decision']=='qahs_override' and rec['qahs_advantage']>=.08


def test_information_firewall():
    obs=make_obs(); a=EvidenceGatedQAHSV34S5(obs,quantum=False)
    install_qahs_action(a,'DOWN'); install_fake_scores(a,{'RIGHT':.6,'DOWN':.5})
    _,rec=a.act(obs,{'selected_action':'RIGHT'})
    txt=json.dumps(rec)
    assert 'true_world' not in txt and 'world_index24' not in txt
    assert rec['arbitration']['active_hidden_world_used'] is False
    assert rec['arbitration']['true_symbol_mapping_used'] is False


if __name__=='__main__':
    test_agreement(); test_llm_wins_when_better(); test_llm_wins_near_tie(); test_qahs_must_earn_override(); test_information_firewall()
    print('evidence-gated V3.4 tests PASS')
