"""Three bounded agents, optional LangGraph state orchestration."""
import os
from typing import TypedDict
import core

class State(TypedDict, total=False):
    records:list
    mode:str
    analysis:dict
    question:str
    topic:str
    reviews:dict
    evidence:list
    answer:dict

def structuring_agent(state):
    return {'analysis':core.analyze(state['records'],state.get('mode','offline'))}

def evidence_agent(state):
    return {'evidence':core.retrieve(state['analysis'],state['question'],state.get('topic',''),state.get('reviews',{}))}

def judgment_agent(state):
    return {'answer':core.ask(state['records'],state['analysis'],state['question'],state.get('topic',''),state.get('reviews',{}),state['evidence'])}

def execute(nodes,state):
    if os.environ.get('YUJIAN_ORCHESTRATOR')=='langgraph':
        try: from langgraph.graph import StateGraph, START, END
        except ImportError: raise ValueError('LangGraph 未安装，请安装 requirements-full.txt 或取消 YUJIAN_ORCHESTRATOR。') from None
        graph=StateGraph(State);last=START
        for node in nodes:
            graph.add_node(node.__name__,node);graph.add_edge(last,node.__name__);last=node.__name__
        graph.add_edge(last,END)
        return graph.compile().invoke(state)
    for node in nodes: state.update(node(state))
    return state

def analyze(records,mode='offline'):
    return execute([structuring_agent],{'records':records,'mode':mode})['analysis']

def ask(records,analysis,question,topic='',reviews=None):
    if not question.strip(): raise ValueError('请输入追问内容。')
    return execute([evidence_agent,judgment_agent],{'records':records,'analysis':analysis,'question':question,'topic':topic,'reviews':reviews or {}})['answer']
