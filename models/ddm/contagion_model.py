"""
contagion_model.py  (ddm)
=========================
Original graph-based implementation of the social-contagion DDM
(first-order and second-order, static / dynamic), used by
models.ddm.experiment_model to simulate the real experiment.

Author : Maryam Karimian
Date   : March 2026
"""


import os
import random
import numpy as np
import networkx as nx
import json

def expSetup_singlePOV_SingleRun(params: dict):
    Nresp = params['Nresp']
    # resp_agents_list = params['resp_agents_list']
    SocDecOnset = params['SocDecOnset']
    SocDecTime = params['SocDecTime']
    steps = params['steps']
    Nagents = params['Nagents']
    reliability_ind = params['reliability_ind']
    misinformation_ratio = params['misinformation_ratio']
    force_decision = params['force_decision']

    '''Neighbours[0] = index of responding agents 
       Neighbours[1] = weights of connections with responding agents
       Neighbours[2] = response time of responding agents
       Neighbours[3] = decision of responding agents
       '''
    Neighbours = np.zeros((4, Nresp))
    dataStates = np.zeros(steps)
    dataDrifts = np.zeros(steps) 
    dataIndSignals = np.zeros(steps)
    dataNeighInput = np.zeros(steps)

    simvars = singlePOV_InitSimVars(params)
    focal_agent = 0
    simvars['focal_agent'] = focal_agent
    resp_agents_list = random.sample(range(1, Nagents+1), Nresp)
    params['resp_agents_list'] = resp_agents_list 
    get_graph_expSetup(params, simvars)
    graph = params['graph']
    simvars['foc_Neighweight'] = simvars['NeighWeight']
    max_weight = simvars['max_weight']
    Neighbours[0] = resp_agents_list
    Neighbours[2] = np.random.randint(SocDecOnset*steps,(SocDecOnset+SocDecTime)*steps, size=Nresp)
    if reliability_ind == 0.5:
        value = random.choices([1,-1], weights=[misinformation_ratio, 1-misinformation_ratio], k=1)[0]
        Neighbours[3] = np.full(Nresp, value)
    else:
        value = random.choices([np.sign(reliability_ind-0.5),-np.sign(reliability_ind-0.5)], weights=[1-misinformation_ratio, misinformation_ratio], k=1)[0] 
        Neighbours[3] = np.full(Nresp, value)
    
    for t in range(steps):
        
        EnvSignal(simvars, params)
        dataIndSignals[t] = simvars['Env_signal']
        
        neighInput = 0 
        for neighbour in Neighbours[0]:
            source = 'agent'+str(int(neighbour))
            target = 'agent'+str(focal_agent) 
            edge_data = graph.get_edge_data(source, target)
            if edge_data is not None and 'weight' in edge_data:
                # weight = round(edge_data['weight']/max_weight,3)
                weight = round(edge_data['weight'],3)
            else:
                weight = 0
            
            Neighbours[1][Neighbours[0].tolist().index(neighbour)] = weight  
            if abs(Neighbours[3][Neighbours[0].tolist().index(neighbour)])==1 and Neighbours[2][Neighbours[0].tolist().index(neighbour)]==t-1:
                neighInput +=  weight * Neighbours[3][Neighbours[0].tolist().index(neighbour)]
                # target receives input from agents that have decided at t-1. Thus, each neighbour sends input to the target only once. 

        simvars['neighInput'] = neighInput
        dataNeighInput[t] = neighInput

        undecided = np.abs(simvars['state']) < 1
        
        if force_decision:
            late_phase = t >= steps - 1000
            if undecided and not late_phase:
                UpdateStates(simvars, params, focal_agent)       
                dataStates[t] = simvars['state']
                dataDrifts[t] = simvars['drift']

            elif undecided and late_phase:
                pb = (t - (steps-1000)) / 1000  # linearly increasing probability from 0 to 1 in the last 1000 steps
                if np.random.rand() > pb:
                    UpdateStates(simvars, params, focal_agent)       
                    dataStates[t] = simvars['state']
                    dataDrifts[t] = simvars['drift']
                else:
                    dataStates[t:] = np.sign(simvars['state'])
                    dataDrifts[t:] = simvars['drift']
                    simvars['response_time'] = t
                    simvars['decision'] = np.sign(simvars['state'])
                    simvars['decision_is_taken'] = True
                    if (reliability_ind == 0.5):
                        simvars['decision_is_correct'] = None
                    elif (int(simvars['state']) == np.sign(reliability_ind-0.5) ): #np.sign(np.mean(dataIndSignals))):
                        simvars['decision_is_correct'] = 1
                    elif (int(simvars['state']) == -np.sign(reliability_ind-0.5) ): #-np.sign(np.mean(dataIndSignals))):
                        simvars['decision_is_correct'] = -1
                    break

            elif not undecided and not simvars['decision_is_taken']:
                dataStates[t:] = np.sign(simvars['state'])
                dataDrifts[t:] = simvars['drift']
                simvars['response_time'] = t
                simvars['decision'] = np.sign(simvars['state'])
                simvars['decision_is_taken'] = True
                if (reliability_ind == 0.5):
                    simvars['decision_is_correct'] = None
                elif (int(simvars['state']) == np.sign(reliability_ind-0.5) ): #np.sign(np.mean(dataIndSignals))):
                    simvars['decision_is_correct'] = 1
                elif (int(simvars['state']) == -np.sign(reliability_ind-0.5) ): #-np.sign(np.mean(dataIndSignals))):
                    simvars['decision_is_correct'] = -1
                break
            
            elif not undecided and simvars['decision_is_taken']:
                break
        
        else:
            if undecided:
                UpdateStates(simvars, params, focal_agent)       
                dataStates[t] = simvars['state']
                dataDrifts[t] = simvars['drift']
                
            elif not simvars['decision_is_taken']:
                dataStates[t:] = np.sign(simvars['state'])
                dataDrifts[t:] = simvars['drift']
                simvars['response_time'] = t
                simvars['decision'] = np.sign(simvars['state'])
                simvars['decision_is_taken'] = True
                if (reliability_ind == 0.5):
                    simvars['decision_is_correct'] = None
                elif (int(simvars['state']) == np.sign(reliability_ind-0.5) ): #np.sign(np.mean(dataIndSignals))):
                    simvars['decision_is_correct'] = 1
                elif (int(simvars['state']) == -np.sign(reliability_ind-0.5) ): #-np.sign(np.mean(dataIndSignals))):
                    simvars['decision_is_correct'] = -1
            else:
                break
        
        # elif (np.abs(simvars['state']) == 1.0 and simvars['decision_is_taken']):
        #     dataStates[t:] = simvars['state']
        #     dataDrifts[t:] = simvars['drift']
        #     # break

    dataDecision = simvars['decision']
    dataAccuracy = simvars['decision_is_correct']
    dataResponseTime = simvars['response_time']
    dataNeighWeight = simvars['foc_Neighweight']
    
    return dataStates, dataDrifts, dataIndSignals, dataNeighInput, dataDecision, dataAccuracy, dataResponseTime, dataNeighWeight, Neighbours


def singlePOV_SingleRun(params: dict):
    
    SocDecOnset = params['SocDecOnset']
    SocDecTime = params['SocDecTime']
    steps = params['steps']
    Nagents = params['Nagents']
    reliability_ind = params['reliability_ind']
    misinformation_ratio = params['misinformation_ratio']
    

    '''Neighbours[0] = index of neighbours (agents except fov) 
       Neighbours[1] = weights of connections with neighbours
       Neighbours[2] = response time of neighbours
       Neighbours[3] = decision of neighbours
       '''
    
    Neighbours = np.zeros((4, Nagents-1))
    dataStates = np.zeros(steps)
    dataDrifts = np.zeros(steps) 
    dataIndSignals = np.zeros(steps)
    dataNeighInput = np.zeros(steps)

    simvars = singlePOV_InitSimVars(params)
    get_graph(params, simvars)
    graph = params['graph']
    find_focal_agent(params, simvars)
    focal_agent = simvars['focal_agent']
    simvars['foc_Neighweight'] = simvars['NeighWeight'][focal_agent-1]
    max_weight = simvars['max_weight']
    allagents = np.arange(1,Nagents+1)
    Neighbours[0] = np.delete(allagents, np.where(allagents == focal_agent))
    Neighbours[2] = np.random.randint(SocDecOnset*steps,(SocDecOnset+SocDecTime)*steps, size=Nagents-1)
    if reliability_ind == 0.5:
        # Neighbours[3] = random.choices([1,-1], weights=[1-misinformation_ratio, misinformation_ratio], k=Nagents-1)
        value = random.choices([1,-1], weights=[1-misinformation_ratio, misinformation_ratio], k=1)[0]
        Neighbours[3] = np.full(Nagents-1, value)
    else:
        # Neighbours[3] = random.choices([np.sign(reliability_ind-0.5),-np.sign(reliability_ind-0.5)], weights=[1-misinformation_ratio, misinformation_ratio], k=Nagents-1)
        value = random.choices([np.sign(reliability_ind-0.5),-np.sign(reliability_ind-0.5)], weights=[1-misinformation_ratio, misinformation_ratio], k=1)[0]
        Neighbours[3] = np.full(Nagents-1, value)
    
    for t in range(steps):
        
        EnvSignal(simvars, params)
        dataIndSignals[t] = simvars['Env_signal']
        
        neighInput = 0 
        for neighbour in Neighbours[0]:
            source = 'agent'+str(int(neighbour))
            target = 'agent'+str(focal_agent) 
            edge_data = graph.get_edge_data(source, target)
            if edge_data is not None and 'weight' in edge_data:
                # weight = round(edge_data['weight']/max_weight,3)
                weight = round(edge_data['weight'],3)
            else:
                weight = 0
            
            Neighbours[1][Neighbours[0].tolist().index(neighbour)] = weight  
            if abs(Neighbours[3][Neighbours[0].tolist().index(neighbour)])==1 and Neighbours[2][Neighbours[0].tolist().index(neighbour)]==t-1:
                neighInput +=  weight * Neighbours[3][Neighbours[0].tolist().index(neighbour)]

        simvars['neighInput'] = neighInput
        dataNeighInput[t] = neighInput
        
        if np.abs(simvars['state']) < 1:
            UpdateStates(simvars, params, focal_agent)       
            dataStates[t] = simvars['state']
            dataDrifts[t] = simvars['drift']
            
        elif (np.abs(simvars['state']) >= 1.0 and not simvars['decision_is_taken']):
            dataStates[t:] = np.sign(simvars['state'])
            dataDrifts[t:] = simvars['drift']
            simvars['response_time'] = t
            simvars['decision'] = np.sign(simvars['state'])
            simvars['decision_is_taken'] = True
            if (reliability_ind == 0.5):
                simvars['decision_is_correct'] = None
            elif (int(simvars['state']) == np.sign(reliability_ind-0.5) ): #np.sign(np.mean(dataIndSignals))):
                simvars['decision_is_correct'] = 1
            elif (int(simvars['state']) == -np.sign(reliability_ind-0.5) ): #-np.sign(np.mean(dataIndSignals))):
                simvars['decision_is_correct'] = -1
        
        # elif (np.abs(simvars['state']) == 1.0 and simvars['decision_is_taken']):
        #     dataStates[t:] = simvars['state']
        #     dataDrifts[t:] = simvars['drift']
        #     # break

    dataDecision = simvars['decision']
    dataAccuracy = simvars['decision_is_correct']
    dataResponseTime = simvars['response_time']
    dataNeighWeight = simvars['foc_Neighweight']
    
    return dataStates, dataDrifts, dataIndSignals, dataNeighInput, dataDecision, dataAccuracy, dataResponseTime, dataNeighWeight, Neighbours
   
    
    
def multiPOV_SingleRun(params: dict):
    
    '''social coupling at time t through discrete amplitude from agents who made 
    a decision in step t-1.
    
    1- generate Nresp none-repeated random integers from between 1 and Nagents. 
    2- Make a 2*(Nagents + 1) array (group_dec_data), with the first row being all 
       responding and none-responding agents, and the second row being the   
       decision, which is zero now and then it may becoms 1 or -1 for resp and foc.
    3- In a time-loop (0 to time_steps):
        3-1- In a loop of resp agents + focal agent 
        3-2- load the graph of the accosiated agent. 
        3-3- Generate the NeighInput[agent] by accumulating every connection strenght * 
             associated decision (second row of group_dec_data). 
        3-4- Run the DDM (UpdateStates func) and update the state of that agent.
        3-5- If the state of an agent reaches to 1 or -1 update the decision in
             group_dec_data
        3-6- Go to 3-2 for the next agent.
    4- Go to 3 for the next time step.
    
    ATTENTION: 
        
     * Normalization of all graphs is based on a unfirm factor.
     That is the size of an agent with 1m distance from the focal individual.
     Therefore, this simulation considers the effect of distance.
    
    group_dec_data[0]: agent index
    group_dec_data[1]: agent's decision
    group_dec_data[2]: agent's decision step
    group_dec_data[3]: agent's decision accuracy
    group_dec_data[4]: agent's Centrality (weighted degree)
    group_dec_data[5]: agent's connections (degree)
    
    '''
    group_dec_data = np.zeros((7, params['Nagents']))
    group_dec_data[0] = np.arange(params['Nagents'])    
    dataStates = np.zeros((params['Nagents'],params['steps'])) 
    dataDrifts = np.zeros((params['Nagents'],params['steps'])) 
    dataIndSignals = np.zeros((params['Nagents'],params['steps']))
    dataNeighInput = np.zeros((params['Nagents'],params['steps']))
    
    simvars = InitSimVars(params) 
    FirstRow_agentSelection(params, simvars)

    get_graph(params, simvars)
    group_dec_data[4] = simvars['NeighWeight']
    group_dec_data[5] = simvars['NeighDegree']
    
    Responders = random.sample(range(1, params['Nagents'] + 1), params['Nresp'])
    # t0 = 200 # perception of the env signal is at its highest probability after 100 dt = 200 ms
    #tow = 600 
    Only_first_row_gets_env_signal = params['Only_first_row_gets_env_signal']   
    for t in range(params['steps']):
        
        # params['ind_signal_rate']  = np.exp(-(t - t0)**2 / tow) #If env signal is perceived as a puls
        for agent in Responders:
            ind = agent-1
            #t0 = np.random.randint(100, 601) # perception of the env signal is at its highest probability after t0 dt = 2t0 ms
            # params['ind_signal_rate']  = np.exp(-(t - t0)**2 / tow) #If env signal is perceived as a puls
            if Only_first_row_gets_env_signal:
                if agent in simvars['last_row_agents']: 
                    EnvNoise(simvars, params)
                    EnvSignal(simvars, params)
                else:
                    simvars['Env_signal'] = 0
                    simvars['Env_noise'] = 0
            else:
                # EnvNoise(simvars, params)
                EnvSignal(simvars, params)

            dataIndSignals[ind,t] = simvars['Env_signal']
            graph = params['graph']
            neighInput = 0 
            for neighbour in range(1,params['Nagents']+1):
                source = 'agent'+str(neighbour)
                target = 'agent'+str(agent) 
                edge_data = graph.get_edge_data(source, target)
                if edge_data is not None and 'weight' in edge_data:
                    weight = round(edge_data['weight'],3)#/params['norm_factor']
                else:
                    weight = 0
                if abs(group_dec_data[1][neighbour-1])==1 and group_dec_data[2][neighbour-1]==t-1:
                    neighInput +=  weight * group_dec_data[1][neighbour-1]#/ params['dt']
                
            dataNeighInput[ind,t] = neighInput# * params['dt']
            simvars['neighInput'] = neighInput
            
            if abs(simvars['state'][ind]) < 1:
                UpdateStates(simvars, params, ind)
            
            elif (np.abs(simvars['state'][ind]) == 1.0 and not simvars['decision_is_taken'][ind]):
                group_dec_data[1][ind] = np.sign(simvars['state'][ind])  
                group_dec_data[2][ind] = t
                    
                if (params['reliability_ind'] == 0.5):
                    group_dec_data[3][ind] = np.nan
                elif (int(simvars['state'][ind]) == np.sign(params['reliability_ind'] - 0.5) ): 
                    group_dec_data[3][ind] = 1
                elif (int(simvars['state'][ind]) == -np.sign(params['reliability_ind'] - 0.5) ): 
                    group_dec_data[3][ind] = -1
                
                simvars['decision_is_taken'][ind] = True
            
            dataStates[ind,t] = simvars['state'][ind]
            dataDrifts[ind,t] = simvars['drift'][ind]
        
    return dataStates, dataDrifts, dataIndSignals, dataNeighInput, group_dec_data


    
def singlePOV_InitSimVars(params: dict) -> dict:

    simvars = {}
    simvars['Env_signal'] = 0
    simvars['Env_noise'] = 0
    simvars['decision_is_taken'] = False
    simvars['decision_is_correct'] = 0
    simvars['NeighWeight'] = 0
    simvars['neighInput'] = 0
    simvars['response_time'] = 0
    simvars['decision'] = 0
    simvars['focal_agent'] = None
    simvars['state'] = 0
    simvars['drift'] = 0
    
    return simvars



def InitSimVars(params: dict) -> dict:
    """
    Initialize run variables from simulation parameters (using just Nagents) as a dict.
    """
    simvars = {}
    simvars['state'] = np.zeros(params['Nagents'])
    simvars['drift'] = np.zeros(params['Nagents'])
    simvars['Env_signal'] = 0
    simvars['Env_noise'] = 0
    simvars['decision_is_taken'] = [False] * (params['Nagents'])
    simvars['NeighWeight'] = np.zeros(params['Nagents'])
    simvars['NeighDegree'] = np.zeros(params['Nagents'])

    return simvars



def find_focal_agent(params, simvars):
    if params['graph_type'] == 'all-to-all':
        simvars['focal_agent'] = 1
    elif params['graph_type'] in ['visual_norm', 'metric_weighted']:
        Nagents = params['Nagents']
        GRAPH_PATH = params['GRAPH_PATH']
        dataName = 'AgentInfo.json' 
        datapath = os.path.join(GRAPH_PATH, dataName).replace('\\', '/')
        with open(datapath, 'r') as json_file:
            agentInfo = json.load(json_file)
            
        Ycoords = [round(agentInfo[f'agent{ind+1}']['position'][1],2) for ind in range(Nagents)]
        minY = min(Ycoords)
        focal_agent = Ycoords.index(minY)+1
        simvars['focal_agent'] = focal_agent

    return



def get_graph_expSetup(params, simvars):
    GRAPH_PATH = params['GRAPH_PATH']
    Gfile = 'graph_norm.gml' #'metric_weighted.gml' #'graph_norm.gml' # 
    GraphPath = os.path.join( GRAPH_PATH, Gfile).replace('\\', '/')
    graph = nx.read_gml(GraphPath, label='label')
    params['graph'] = graph
    
    NeighDegree = 0
    NeighWeight = 0
    max_weight = 0
    focal_agent = simvars['focal_agent']
    target = 'agent'+str(focal_agent)
    for j in range(1,params['Nagents']+1):
        source = 'agent'+str(j)
        edge_data = graph.get_edge_data(source, target)
        if edge_data is not None and 'weight' in edge_data:
            weight = round(edge_data['weight'],3)
            NeighDegree += 1
        else:
            weight = 0

        max_weight = max(max_weight, weight)
        NeighWeight += weight

    simvars['NeighWeight'] = NeighWeight
    simvars['NeighDegree'] = NeighDegree
    simvars['max_weight'] = max_weight
    
    return



def get_graph(params, simvars):
    
    if params['graph_type'] == 'all-to-all':
        graph = nx.complete_graph(params['Nagents'])
        for i in range(1,params['Nagents']+1):
            for j in range(1,params['Nagents']+1):
                if i != j:
                    graph.add_edge('agent'+str(i), 'agent'+str(j), weight=1)
                else:
                    graph.add_edge('agent'+str(i), 'agent'+str(j), weight=0)
        params['graph'] = graph
        simvars['NeighWeight'] = np.full(params['Nagents'], params['Nagents']-1)
        simvars['NeighDegree'] = np.full(params['Nagents'], params['Nagents']-1)
        simvars['max_weight'] = 1
    
    elif params['graph_type'] in ['visual_norm', 'metric_weighted']:
        GRAPH_PATH = params['GRAPH_PATH']
        Gfile = 'graph_norm.gml' #'metric_weighted.gml' #'graph_norm.gml' #'graph.gml'
        GraphPath = os.path.join( GRAPH_PATH, Gfile).replace('\\', '/')
        graph = nx.read_gml(GraphPath, label='label')
        params['graph'] = graph
        
        NeighWeight = np.zeros(params['Nagents'])
        NeighDegree = np.zeros(params['Nagents'])
        
        max_weight = 0
        for i in range(1,params['Nagents']+1):
            target = 'agent'+str(i)
            for j in range(1,params['Nagents']+1):
                source = 'agent'+str(j)
                edge_data = graph.get_edge_data(source, target)
                if edge_data is not None and 'weight' in edge_data:
                    weight = round(edge_data['weight'],3)
                    NeighDegree[i-1] += 1
                else:
                    weight = 0

                max_weight = max(max_weight, weight)
                NeighWeight[i-1] += weight    
        params['norm_factor'] = round(max_weight,3)
        simvars['NeighWeight'] = NeighWeight
        simvars['NeighDegree'] = NeighDegree
        simvars['max_weight'] = max_weight
    
    return



def FirstRow_agentSelection(params, simvars):
    Nagents = params['Nagents']
    dens = params['dens']
    GRAPH_PATH = params['GRAPH_PATH']
    dataName = 'AgentInfo.json'
    datapath = os.path.join(GRAPH_PATH, dataName).replace('\\', '/')
    with open(datapath, 'r') as json_file:
        agentInfo = json.load(json_file)
        
    Ycoords = [round(agentInfo[f'agent{ind+1}']['position'][1],2) for ind in range(Nagents)]
    maxY = max(Ycoords)
    d = round(np.sqrt(2/(dens*np.sqrt(3))),2)
    last_row_agents = []    
    for ind in range(Nagents):
        Y = agentInfo[f'agent{ind+1}']['position'][1]
        if Y >= maxY-d:
            last_row_agents.append(ind+1)

    simvars['last_row_agents'] = last_row_agents
    return



def UpdateStates(simvars: dict, params: dict, agent):
           
    if (params['model_order'] == 1):
        if simvars['NeighWeight'][agent] == 0:
            simvars['NeighWeight'][agent] = 1 # To prevent NaN values when normalizing with neighweight

        simvars['drift'][agent] = -params['gamma'] * simvars['state'][agent] * params['dt'] \
        + simvars['Env_signal'][agent]+ simvars['manual_signals']\
        + params['mu'] * simvars['neighInput'][agent] * params['dt']\
        + np.random.normal(scale=params['noise'], size=params['Nagents'])
            
        simvars['state'][agent] += simvars['drift'][agent]

    elif (params['model_order'] == 2 and params['contagion_model'] == 'dynamicDDM'):
        if simvars['NeighWeight'][agent] == 0:
            simvars['NeighWeight'][agent] = 1 # To prevent NaN values when normalizing with neighweight
            
        '''COND 1 --> Graph = graph_norm.gml (Visual or metric) --> pure effect of distance with metric network'''
        simvars['drift'][agent] += (-params['gamma_beta'] * simvars['drift'][agent] + simvars['Env_signal'] + params['mu']*simvars['neighInput']*params['dt'] )  
        
        '''COND 2 --> Graph = graph_norm.gml or graph.gml (Visual)'''
        # simvars['drift'][agent] += (-params['gamma_beta'] * simvars['drift'][agent] + simvars['Env_signal'] + params['mu']*(simvars['neighInput'] / simvars['NeighWeight'][agent])*params['dt'] )
        
        '''COND 3 --> Graph = graph.gml (Visual) --> pure effect of occlusion'''
        # simvars['drift'][agent] += (-params['gamma_beta'] * simvars['drift'][agent] + simvars['Env_signal'] + params['mu']*(simvars['neighInput']/simvars['max_weight'])*params['dt'] ) 
        
        simvars['state'][agent] += (-params['gamma'] * simvars['state'][agent]+ simvars['drift'][agent] + np.random.normal(scale=params['noise'], size=1)[0] )\
        * params['dt']
            
        if np.abs(simvars['state'][agent]) > 1.0:
            simvars['state'][agent] = np.sign(simvars['state'][agent])
            
        simvars['state'][agent] = round(simvars['state'][agent],3)
        simvars['drift'][agent] = round(simvars['drift'][agent],3)
            
    elif (params['model_order'] == 2 and params['contagion_model'] == 'staticDDM'):
        if simvars['foc_Neighweight'] == 0:
            simvars['foc_Neighweight'] = 1 # To prevent NaN values when normalizing with neighweight
            
        simvars['drift'] += (-params['gamma_beta'] * simvars['drift'] + simvars['Env_signal'] + params['mu']* (simvars['neighInput'] / simvars['foc_Neighweight'])) * params['dt']   
                
        # simvars['drift'] += (-params['gamma_beta'] * simvars['drift'] + simvars['Env_signal'] + (params['mu']/simvars['max_weight']) * simvars['neighInput']) * params['dt']   

        # simvars['drift'] += (-params['gamma_beta'] * simvars['drift'] + simvars['Env_signal'] + (params['mu']) * simvars['neighInput']) * params['dt']   

        simvars['state'] += (-params['gamma'] * simvars['state'] + simvars['drift'] + np.random.normal(scale=params['noise'], size=1)[0] ) * params['dt']

        if np.abs(simvars['state']) > 1.0:
            simvars['state'] = np.sign(simvars['state'])
            
        simvars['state'] = round(simvars['state'],3)
        simvars['drift'] = round(simvars['drift'],3)   
    return 


    
def EnvNoise(simvars, params):

    simvars['Env_noise'] = 0 
    values = [params['ind_noise_amplitude'], -params['ind_noise_amplitude']]
    probabilities = [0.5,0.5]
    rnd = np.random.rand()
    if rnd < params['ind_noise_rate'] * params['dt']:
        rnd1 = random.choices(values, weights=probabilities, k=1)[0]
        simvars['Env_noise'] = rnd1 
        
    return



def EnvSignal(simvars, params):
    
    ''' This function can also include the effect of distance from the screen
    to scale the Envsignal as a (linear) function of distance'''
    EnvNoise(simvars, params)
    simvars['Env_signal'] = 0
    reliability = params['reliability_ind']
    values = [params['signal_amplitude'], -params['signal_amplitude']]
    probabilities = [reliability, 1.0 - reliability]
    rnd = np.random.rand()
    if rnd < params['ind_signal_rate'] * params['dt']:
        rnd2 = random.choices(values, weights=probabilities, k=1)[0]
        simvars['Env_signal'] = rnd2 + simvars['Env_noise']
    else:
        simvars['Env_signal'] = simvars['Env_noise']
    
    return 
