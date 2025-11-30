# baseline_team.py
# ---------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# baseline_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import random
import util

from capture_agents import CaptureAgent
from game import Directions
from util import nearest_point, PriorityQueue


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --redOpts and --blueOpts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########

class ReflexCaptureAgent(CaptureAgent):

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)

        self.start_position = None
        self.boundary_positions = []
        self.return_food_threshold = 3


    #INIT
    def register_initial_state(self, game_state):

        super().register_initial_state(game_state)

        # START
        self.start_position = game_state.get_agent_position(self.index)
        layout = game_state.data.layout
        walls = layout.walls

        #BOUNDARIES
        mid_x = layout.width // 2

        if self.red:
            boundary_x = mid_x - 1
        else:
            boundary_x = mid_x

        self.boundary_positions = []
        for y in range(layout.height):
            if not walls[boundary_x][y]:
                self.boundary_positions.append((boundary_x, y))


    #DESITIONS
    def choose_action(self, game_state):

        legal_actions = game_state.get_legal_actions(self.index)

        if len(legal_actions) == 0:
            return Directions.STOP

        if self.should_return_home(game_state):
            return self.a_star_boundary(game_state, legal_actions)

        action_values = []
        for action in legal_actions:
            value = self.evaluate(game_state, action)
            action_values.append(value)

        max_value = max(action_values)

        best_actions = []
        for action, value in zip(legal_actions, action_values):
            if value == max_value:
                best_actions.append(action)

        food_left = len(self.get_food(game_state).as_list())
        if food_left <= 5: # we do not have that necessity of eating dots when just a few of them are remaining
            return self.a_star_start(game_state, legal_actions)

        return random.choice(best_actions)


    # NEXT STATE
    def get_successor(self, game_state, action):

        successor = game_state.generate_successor(self.index, action)
        position = successor.get_agent_state(self.index).get_position()

        if position != nearest_point(position):
            return successor.generate_successor(self.index, action)

        return successor


    # EVAL
    def evaluate(self, game_state, action):

        features = self.get_features(game_state, action)
        weights = self.get_weights(game_state, action)

        return features * weights


    def get_features(self, game_state, action):

        features = util.Counter()
        successor = self.get_successor(game_state, action)
        if action == Directions.STOP:
            features["stop"] = 1

        # evoit reverse movement
        current_direction = game_state.get_agent_state(self.index).configuration.direction
        reverse_direction = Directions.REVERSE[current_direction]
        if action == reverse_direction:
            features["reverse"] = 1

        return features


    def get_weights(self, game_state, action):

        current_state = game_state.get_agent_state(self.index)
        carrying = current_state.num_carrying

        # penalties
        STOP_PENALTY = -50
        REVERSE_PENALTY = -2
        DANGER_PENALTY = -1000

        if carrying > self.return_food_threshold:
            return {
                'food_remaining': 1,
                'distance_to_food': 0,
                'ghost_distance': 0,
                'carrying_food': 100,
                'dist_to_home': -100,
                'danger_proximity': DANGER_PENALTY,
                'stop': STOP_PENALTY,
                'reverse': REVERSE_PENALTY
            }
        
        else:
            return {
                'food_remaining': 10,
                'distance_to_food': -1,
                'ghost_distance': 1,
                'carrying_food': 0,
                'dist_to_home': 0,
                'danger_proximity': DANGER_PENALTY,
                'stop': STOP_PENALTY,
                'reverse': REVERSE_PENALTY
            }

  
    # RETURN HOME 
    def should_return_home(self, game_state):

        my_state = game_state.get_agent_state(self.index)

        if not my_state.is_pacman:
            return False

        # enough food
        if my_state.num_carrying >= self.return_food_threshold:
            return True

        # ghost
        visible_ghosts = self.get_visible_enemies(game_state, only_ghosts=True)
        if len(visible_ghosts) > 0:
            my_position = my_state.get_position()

            min_distance = float('inf')
            for ghost in visible_ghosts:

                if ghost.scared_timer > 5:
                    continue
                dist = self.get_maze_distance(my_position, ghost.get_position())
                if dist < min_distance:
                    min_distance = dist

            if min_distance <= 4:
                return True

        # may be a ghost
        agent_distances = game_state.get_agent_distances()
        if agent_distances is not None:
            enemy_indices = self.get_opponents(game_state)

            enemy_states = []
            for idx in enemy_indices:
                state = game_state.get_agent_state(idx)
                enemy_states.append(state)
            
            for i, enemy_idx in enumerate(enemy_indices):
                enemy_state = enemy_states[i]
                
                if enemy_state.is_pacman:
                    continue
                
                is_visible = enemy_state.get_position() is not None
                
                if not is_visible and agent_distances[enemy_idx] is not None:
                    noisy_distance = agent_distances[enemy_idx]
                    if noisy_distance <= 3:
                        return True
                    
        return False


    def a_star_boundary(self, game_state, legal_actions):

        current_pos = game_state.get_agent_position(self.index)
        
        if current_pos is None or len(self.boundary_positions) == 0:
            best_action = Directions.STOP
            shortest_distance = float("inf")
            
            for action in legal_actions:
                successor = self.get_successor(game_state, action)
                position = successor.get_agent_position(self.index)
                
                if position is None:
                    continue
                
                distance = self.distance_to_boundary(position)
                
                if distance < shortest_distance:
                    shortest_distance = distance
                    best_action = action
            
            return best_action

        closest_boundary = min(self.boundary_positions, key=lambda pos: self.get_maze_distance(current_pos, pos))

        # GBFS --> f(n) = h(n)
        best_action = Directions.STOP
        best_score = float('inf')
        
        for action in legal_actions:
            successor = self.get_successor(game_state, action)
            next_pos = successor.get_agent_position(self.index)
            
            if next_pos is None:
                continue
            
            #h(n)
            h_cost = self.get_maze_distance(next_pos, closest_boundary)
            
            if h_cost < best_score:
                best_score = h_cost
                best_action = action
        
        return best_action if best_action != Directions.STOP or len(legal_actions) == 0 else legal_actions[0]


    def a_star_start(self, game_state, legal_actions, max_depth=10):

        current_pos = game_state.get_agent_position(self.index)
        
        if current_pos is None or self.start_position is None:
            best_action = Directions.STOP
            shortest = float("inf")
            
            for action in legal_actions:
                successor = self.get_successor(game_state, action)
                position = successor.get_agent_position(self.index)
                
                if position is None:
                    continue
                
                distance_to_start = self.get_maze_distance(self.start_position, position)
                
                if distance_to_start < shortest:
                    shortest = distance_to_start
                    best_action = action
            
            return best_action

        #A*
        best_action = Directions.STOP
        best_score = float('inf')
        

        for action in legal_actions:
            successor = self.get_successor(game_state, action)
            next_pos = successor.get_agent_position(self.index)
            
            if next_pos is None:
                continue
            
            #h(n)
            h_cost = self.get_maze_distance(next_pos, self.start_position)
            
            if h_cost < best_score:
                best_score = h_cost
                best_action = action
        
        return best_action if best_action != Directions.STOP or len(legal_actions) == 0 else legal_actions[0]


    #UTILS
    def distance_to_boundary(self, position):

        if len(self.boundary_positions) == 0:
            return 0

        distances = []
        for boundary_pos in self.boundary_positions:
            dist = self.get_maze_distance(position, boundary_pos)
            distances.append(dist)
        return min(distances)


    def get_visible_enemies(self, game_state, only_ghosts=False):

        enemy_indices = self.get_opponents(game_state)
        enemy_states = [
            game_state.get_agent_state(idx)
            for idx in enemy_indices
        ]

        visible = []
        for state in enemy_states:
            if state.get_position() is not None:
                visible.append(state)

        if only_ghosts:
            filtered_visible = []
            for enemy in visible:
                if not enemy.is_pacman:
                    filtered_visible.append(enemy)
            visible = filtered_visible

        return visible


    def is_in_own_territory(self, position):

        if len(self.boundary_positions) == 0:
            return True

        boundary_x = self.boundary_positions[0][0]

        if self.red:
            return position[0] <= boundary_x
        else:
            return position[0] >= boundary_x


    #minimax with pruning
    def minimax_choose_action(self, game_state, legal_actions, depth=2):

        if len(legal_actions) == 0:
            return Directions.STOP

        best_action = legal_actions[0]
        best_value = float('-inf')
        alpha = float('-inf')
        beta = float('inf')

        for action in legal_actions:
            successor = self.get_successor(game_state, action)
            next_agent = self.get_next_agent_index(game_state)
            value = self.minimax_value(successor, depth - 1, next_agent, alpha, beta, False)
            
            if value > best_value:
                best_value = value
                best_action = action
            
            alpha = max(alpha, best_value)
            if beta <= alpha:
                break #prune
        
        return best_action


    def minimax_value(self, game_state, depth, agent_index, alpha, beta, max):

        if depth == 0:
            return self.evaluate_state_for_minimax(game_state)
        
        legal_actions = game_state.get_legal_actions(agent_index)
        if len(legal_actions) == 0:
            return self.evaluate_state_for_minimax(game_state)
        
        #MAX (we)
        if max:
            value = float('-inf')

            for action in legal_actions:
                successor = self.get_successor(game_state, action)
                next_agent = self.get_next_agent_index(game_state)
                value = max(value, self.minimax_value(successor, depth - 1, next_agent, alpha, beta, False))
                alpha = max(alpha, value)
                if beta <= alpha:
                    break #prune

            return value
        
        #MIN (enemy)
        else:
            value = float('inf')

            for action in legal_actions:
                successor = self.get_successor(game_state, action)
                next_agent = self.get_next_agent_index(game_state)
                value = min(value, self.minimax_value(successor, depth - 1, next_agent, alpha, beta, True))
                beta = min(beta, value)
                if beta <= alpha:
                    break #prune

            return value


    def evaluate_state_for_minimax(self, game_state):

        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        
        if my_pos is None:
            return 0
        
        score = 0
        score += my_state.num_carrying * 10
        
        visible_ghosts = self.get_visible_enemies(game_state, only_ghosts=True)
        for ghost in visible_ghosts:
            dist = self.get_maze_distance(my_pos, ghost.get_position())
            if dist < 3:
                score -= 1000
            elif dist < 5:
                score -= 100
        
        if my_state.is_pacman and my_state.num_carrying > 0:
            if not self.is_in_own_territory(my_pos):
                score += 50
        
        if not my_state.is_pacman and my_state.num_carrying == 0:
            score -= 20
        
        return score


    def get_next_agent_index(self, game_state):

        current_index = self.index
        opponent_indices = self.get_opponents(game_state)
        
        return opponent_indices[0] if opponent_indices else current_index


    def a_star_to_food(self, game_state, food_list, max_depth=10):

        current_pos = game_state.get_agent_position(self.index)
        if current_pos is None or len(food_list) == 0:
            return None
        
        legal_actions = game_state.get_legal_actions(self.index)
        if len(legal_actions) == 0:
            return None
        
        best_food = None
        best_score = float('inf')
        
        for food_pos in food_list:
            distance = self.get_maze_distance(current_pos, food_pos)
            
            ghost_penalty = 0
            visible_ghosts = self.get_visible_enemies(game_state, only_ghosts=True)
            
            for ghost in visible_ghosts:
                ghost_dist = self.get_maze_distance(food_pos, ghost.get_position())
                if ghost_dist < 5:
                    ghost_penalty += (6 - ghost_dist) * 5
            
            score = distance + ghost_penalty
            if score < best_score:
                best_score = score
                best_food = food_pos
        
        if best_food is None:
            return None

        # A* 
        best_action = None
        best_distance = float('inf')
        
        for action in legal_actions:
            successor = self.get_successor(game_state, action)
            next_pos = successor.get_agent_position(self.index)
            
            if next_pos is None:
                continue
            
            distance = self.get_maze_distance(next_pos, best_food)
            if distance < best_distance:
                best_distance = distance
                best_action = action
        
        return best_action





class OffensiveReflexAgent(ReflexCaptureAgent):

    def __init__(self, index, time_for_computing=.1):

        super().__init__(index, time_for_computing)
        
        self.known_food_positions = set()  # positions with food
        self.death_position_with_food = None  # pos where we died and left food

        #control variables
        self.last_position = None 
        self.last_carrying = 0
        self.was_pacman = False
        
        #recent pos
        self.position_history = [] 
        self.history_size = 8
        
        # return param
        self.base_return_threshold = 3
        self.scared_ghosts_return_threshold = 6

    def register_initial_state(self, game_state):

        super().register_initial_state(game_state)
        
        self.known_food_positions = set()
        self.death_position_with_food = None
        self.last_position = game_state.get_agent_position(self.index)
        self.last_carrying = 0
        self.was_pacman = False
        self.position_history = []
        
        # detector de callejones sin salida
        layout = game_state.data.layout
        walls = layout.walls
        
        self.dead_ends = set()

        for x in range(layout.width):
            for y in range(layout.height):

                if walls[x][y]:
                    continue

                open_neighbors = 0
                for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
                    nx = x + dx
                    ny = y + dy

                    if 0 <= nx < layout.width and 0 <= ny < layout.height:
                        if not walls[nx][ny]:
                            open_neighbors += 1

                if open_neighbors == 1:
                    self.dead_ends.add((x, y))


    def choose_action(self, game_state):

        current_state = game_state.get_agent_state(self.index)
        current_position = current_state.get_position()
        current_carrying = current_state.num_carrying
        
        #know if we died carrying +3 bullets
        was_pacman_before = self.was_pacman
        had_many_food = self.last_carrying > 3
        is_now_ghost = not current_state.is_pacman
        carrying_dropped = current_carrying == 0
        respawned = self.is_in_own_territory(current_position)
        
        if (was_pacman_before and had_many_food and (is_now_ghost or carrying_dropped) and respawned):
            if (self.last_position is not None and not self.is_in_own_territory(self.last_position)):
                self.death_position_with_food = self.last_position
        
        if (self.death_position_with_food is not None and current_position == self.death_position_with_food): 
            food_list = self.get_food(game_state).as_list()
            if self.death_position_with_food not in food_list:
                self.death_position_with_food = None
        
        has_death_position = self.death_position_with_food is not None
        is_pacman = current_state.is_pacman
        death_in_enemy_territory = (has_death_position and not self.is_in_own_territory(self.death_position_with_food))
        
        if has_death_position and is_pacman and death_in_enemy_territory:
            #go to where we died
            legal_actions = game_state.get_legal_actions(self.index)
            if len(legal_actions) == 0:
                return Directions.STOP
            
            best_action = Directions.STOP
            shortest_distance = float("inf")
            
            for action in legal_actions:
                successor = self.get_successor(game_state, action)
                position = successor.get_agent_position(self.index)
                distance = self.get_maze_distance(position, self.death_position_with_food)
                
                if distance < shortest_distance:
                    shortest_distance = distance
                    best_action = action
            
            return best_action
        

        # SCARED GHOSTS
        enemy_states = []
        for i in self.get_opponents(game_state):
            state = game_state.get_agent_state(i)
            enemy_states.append(state)
        
        enemies_are_scared = False
        for enemy in enemy_states:
            is_ghost = not enemy.is_pacman
            is_visible = enemy.get_position() is not None
            is_scared = enemy.scared_timer > 5 #if less, we might want to run away
            
            if is_ghost and is_visible and is_scared:
                enemies_are_scared = True
                break
        
        if enemies_are_scared:
            self.return_food_threshold = self.scared_ghosts_return_threshold #we eat more bullets cause we cant die
        else:
            self.return_food_threshold = self.base_return_threshold
        
        if current_position is not None:
            self.position_history.append(current_position)
            if len(self.position_history) > self.history_size:
                self.position_history.pop(0)
        
        self.last_position = current_position
        self.last_carrying = current_carrying
        self.was_pacman = current_state.is_pacman
        
        return self.choose_action_astar(game_state)


    def choose_action_astar(self, game_state):

        legal_actions = game_state.get_legal_actions(self.index)
        
        if len(legal_actions) == 0:
            return Directions.STOP

        # return home --> use A*
        if self.should_return_home(game_state):
            action = self.a_star_boundary(game_state, legal_actions)
            if action and action in legal_actions:
                return action
            return legal_actions[0] if len(legal_actions) > 0 else Directions.STOP

        visible_ghosts = self.get_visible_enemies(game_state, only_ghosts=True)
        has_enemies_nearby = False
        
        if visible_ghosts:
            my_pos = game_state.get_agent_position(self.index)
            if my_pos:
                distanciasGhosts = []
                for g in visible_ghosts:
                    distancia = self.get_maze_distance(my_pos, g.get_position())
                    distanciasGhosts.append(distancia)
                    
                min_ghost_dist = min(distanciasGhosts)
                if min_ghost_dist < 6:
                    has_enemies_nearby = True
        
        if not has_enemies_nearby:
            agent_distances = game_state.get_agent_distances()
            if agent_distances is not None:
                enemy_indices = self.get_opponents(game_state)
                for enemy_idx in enemy_indices:
                    enemy_state = game_state.get_agent_state(enemy_idx)
                    if enemy_state.get_position() is None:
                        noisy_distance = None
                        if isinstance(agent_distances, dict):
                            noisy_distance = agent_distances.get(enemy_idx)
                        elif isinstance(agent_distances, list) and enemy_idx < len(agent_distances):
                            noisy_distance = agent_distances[enemy_idx]
                        
                        if noisy_distance is not None and noisy_distance < 6:
                            has_enemies_nearby = True
                            break

        if has_enemies_nearby:
            try:
                minimax_action = self.minimax_choose_action(game_state, legal_actions, depth=2)
                if minimax_action and minimax_action in legal_actions:
                    return minimax_action
            except Exception:
                pass

        # A* to look after food
        food_list = self.get_food(game_state).as_list()
        safe_to_search_food = not has_enemies_nearby
        
        if len(food_list) > 0 and safe_to_search_food:
            a_star_action = self.a_star_to_food(game_state, food_list, max_depth=10)
            if a_star_action and a_star_action in legal_actions:
                return a_star_action

        try:
            action_values = []
            for action in legal_actions:
                value = self.evaluate(game_state, action)
                action_values.append(value)

            if len(action_values) == 0:
                return legal_actions[0] if len(legal_actions) > 0 else Directions.STOP

            max_value = max(action_values)
            best_actions = []
            for action, value in zip(legal_actions, action_values):
                if value == max_value:
                    best_actions.append(action)

            food_left = len(food_list)
            if food_left <= 5:
                action = self.a_star_start(game_state, legal_actions)
                if action and action in legal_actions:
                    return action

            if len(best_actions) == 0:
                return legal_actions[0] if len(legal_actions) > 0 else Directions.STOP
            
            return random.choice(best_actions)
        except Exception:
            return legal_actions[0] if len(legal_actions) > 0 else Directions.STOP


    def evaluate_state_for_minimax(self, game_state):

        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        
        if my_pos is None:
            return 0
        
        score = 0
        
        score += my_state.num_carrying * 15
        
        food_list = self.get_food(game_state).as_list()
        score += (100 - len(food_list)) * 2
        
        visible_ghosts = self.get_visible_enemies(game_state, only_ghosts=True)
        for ghost in visible_ghosts:
            dist = self.get_maze_distance(my_pos, ghost.get_position())
            if dist < 2:
                score -= 2000
            elif dist < 3:
                score -= 500
            elif dist < 5:
                score -= 100
        
        if my_state.is_pacman and my_state.num_carrying > 0:
            if not self.is_in_own_territory(my_pos):
                score += 100
        
        if not my_state.is_pacman and my_state.num_carrying == 0:
            score -= 30
        
        if hasattr(self, 'known_food_positions') and len(self.known_food_positions) > 0:
            if my_state.is_pacman:
                dists = []
                for pos in self.known_food_positions:
                    if not self.is_in_own_territory(pos):
                        dist = self.get_maze_distance(my_pos, pos)
                        dists.append(dist)

                minDistancia = min(dists)
                score += max(0, 20 - minDistancia)
        
        return score


    def get_features(self, game_state, action):
        
        features = util.Counter()

        successor = self.get_successor(game_state, action)
        my_state = successor.get_agent_state(self.index)
        my_position = my_state.get_position()

        food_list = self.get_food(successor).as_list()

        if my_state.is_pacman:
            current_food_set = set(food_list)
            self.known_food_positions = self.known_food_positions.intersection(current_food_set)

            for food_pos in food_list:
                self.known_food_positions.add(food_pos) #we know there is food there


        features["food_remaining"] = -len(food_list)
        
        if len(food_list) > 0 and my_state.is_pacman:
            min_food_dist = min([self.get_maze_distance(my_position, food_pos) 
                                for food_pos in food_list])
            features["proximity_to_food"] = max(0, 10 - min_food_dist)

        if len(food_list) > 0:
            distances_to_food = []
            for food_position in food_list:
                dist = self.get_maze_distance(my_position, food_position)
                distances_to_food.append(dist)
            features["distance_to_food"] = min(distances_to_food)

        else:
            features["distance_to_food"] = 0
            
            if my_state.is_pacman and len(self.known_food_positions) > 0:
                distances_to_known = []
                for known_pos in self.known_food_positions:
                    if not self.is_in_own_territory(known_pos):
                        dist = self.get_maze_distance(my_position, known_pos)
                        distances_to_known.append(dist)
                
                if distances_to_known:
                    features["distance_to_known_food"] = min(distances_to_known)
                else:
                    features["distance_to_known_food"] = 0
            else:
                features["distance_to_known_food"] = 0
            
            if (my_state.is_pacman and self.death_position_with_food is not None):
                if not self.is_in_own_territory(self.death_position_with_food):
                    dist_to_death = self.get_maze_distance(my_position, self.death_position_with_food)
                    features["distance_to_death_food"] = dist_to_death
                else:
                    features["distance_to_death_food"] = 0
            else:
                features["distance_to_death_food"] = 0


        features["is_pacman"] = 1 if my_state.is_pacman else 0

        enemy_states = []
        for i in self.get_opponents(successor):
            state = successor.get_agent_state(i)
            enemy_states.append(state)

        visible_ghosts = []
        for enemy in enemy_states:
            is_ghost = not enemy.is_pacman
            is_visible = enemy.get_position() is not None
            if is_ghost and is_visible:
                visible_ghosts.append(enemy)

        features["ghost_distance"] = 0
        features["danger_proximity"] = 0

        if my_state.is_pacman and len(visible_ghosts) > 0:
            ghost_distances = []
            for ghost in visible_ghosts:
                dist = self.get_maze_distance(my_position, ghost.get_position())
                ghost_distances.append(dist)
            
            min_ghost_distance = min(ghost_distances)
            features["ghost_distance"] = min_ghost_distance

            # get out if ghost is very close
            if min_ghost_distance < 4:
                features["danger_proximity"] = 1.0 / min_ghost_distance

        
        features["invisible_enemy_proximity"] = 0
        
        if my_state.is_pacman:
            agent_distances = game_state.get_agent_distances()
            if agent_distances is not None:
                enemy_indices = self.get_opponents(game_state)
                
                invisible_enemy_distances = []
                for enemy_idx in enemy_indices:
                    enemy_state = game_state.get_agent_state(enemy_idx)
                    
                    is_visible = enemy_state.get_position() is not None
                    
                    if not is_visible and agent_distances[enemy_idx] is not None:
                        noisy_distance = agent_distances[enemy_idx]

                        if noisy_distance < 8:  #more than 8 slots away, we don't care
                            invisible_enemy_distances.append(noisy_distance)
                
                if invisible_enemy_distances:
                    min_invisible_distance = min(invisible_enemy_distances)
                    features["invisible_enemy_proximity"] = 1.0 / (min_invisible_distance + 1)


        features["in_dead_end_danger"] = 0

        is_pacman = my_state.is_pacman
        has_visible_ghosts = len(visible_ghosts) > 0
        has_dead_ends = hasattr(self, 'dead_ends')
        
        if is_pacman and has_visible_ghosts and has_dead_ends:
            ghost_distances = []
            for ghost in visible_ghosts:
                dist = self.get_maze_distance(my_position, ghost.get_position())
                ghost_distances.append(dist)

            min_ghost_distance = min(ghost_distances)

            food_list = self.get_food(successor).as_list()
            food_in_deadend = my_position in food_list
            is_dead_end = my_position in self.dead_ends
            ghost_too_close = min_ghost_distance <= 5

            if is_dead_end and ghost_too_close and not food_in_deadend:
                features["in_dead_end_danger"] = 1


        carrying = my_state.num_carrying
        features["carrying_food"] = carrying

        distance_home = self.get_maze_distance(my_position, self.start_position)
        features["dist_to_home"] = distance_home

        if action == Directions.STOP:
            features["stop"] = 1

        features["recent_position_penalty"] = 0
        
        if len(self.position_history) >= 4:
            recent_positions = self.position_history[-4:]
            unique_positions = set(recent_positions)
            num_unique = len(unique_positions)
            
            if num_unique <= 2:
                #cleer cycle
                if my_position in recent_positions:
                    count = recent_positions.count(my_position)
                    features["recent_position_penalty"] = count * 5
            elif num_unique == 3:
                # might be a cycle
                if my_position in recent_positions:
                    features["recent_position_penalty"] = 3
            
            if len(recent_positions) >= 4:
                y_positions = [pos[1] for pos in recent_positions if pos is not None]
                if len(y_positions) >= 4:
                    unique_y = set(y_positions)
                    if len(unique_y) == 2:
                        if (y_positions[0] == y_positions[2] and y_positions[1] == y_positions[3] and y_positions[0] != y_positions[1]):
                            features["recent_position_penalty"] = 10

        return features
    

    def get_weights(self, game_state, action):

        current_state = game_state.get_agent_state(self.index)
        carrying = current_state.num_carrying

        if carrying > self.return_food_threshold:
            return {
                "food_remaining": 1,
                "distance_to_food": 0,
                "ghost_distance": 0,
                "carrying_food": 100,
                "dist_to_home": -100,
                "danger_proximity": -1000,
                "invisible_enemy_proximity": -500,
                "recent_position_penalty": -100,
                "stop": -50,
                "in_dead_end_danger": -20,
                "proximity_to_food": 0
            }

        if self.death_position_with_food is not None:
            return {
                "food_remaining": 15,
                "distance_to_food": -2, 
                "distance_to_known_food": -3,  
                "distance_to_death_food": -8, 
                "ghost_distance": 1,
                "carrying_food": 0,
                "dist_to_home": 0,
                "danger_proximity": -1000,
                "invisible_enemy_proximity": -300,
                "recent_position_penalty": -100,
                "stop": -20, 
                "in_dead_end_danger": -20,
                "proximity_to_food": 15 
            }
        else:
            return {
                "food_remaining": 15, 
                "distance_to_food": -2, 
                "distance_to_known_food": -3,
                "distance_to_death_food": 0,
                "ghost_distance": 1,
                "carrying_food": 0,
                "dist_to_home": 0,
                "danger_proximity": -800, 
                "invisible_enemy_proximity": -200,  
                "recent_position_penalty": -100,
                "stop": -20,  
                "in_dead_end_danger": -15, 
                "proximity_to_food": 15 
            }





class DefensiveReflexAgent(ReflexCaptureAgent):

    def __init__(self, index, time_for_computing=.1):

        super().__init__(index, time_for_computing)

        #last 6 pos
        self.position_history = []
        self.history_size = 6  


    def choose_action(self, game_state):

        current_state = game_state.get_agent_state(self.index)
        current_position = current_state.get_position()
        
        if current_position is not None:
            self.position_history.append(current_position)
            if len(self.position_history) > self.history_size:
                self.position_history.pop(0)
        
        return super().choose_action(game_state)


    def get_features(self, game_state, action):

        features = util.Counter()
        successor = self.get_successor(game_state, action)
        my_state = successor.get_agent_state(self.index)
        my_position = my_state.get_position()

        if my_state.is_pacman:
            features["on_defense"] = 0
        else:
            features["on_defense"] = 1
        
        # evoit staying on a bullet
        if not my_state.is_pacman:
            food_list = self.get_food(successor).as_list()
            if my_position in food_list:
                features["on_food_as_ghost"] = 1
            else:
                features["on_food_as_ghost"] = 0


        # ENEMYES
        enemy_states = []
        for i in self.get_opponents(successor):
            state = successor.get_agent_state(i)
            enemy_states.append(state)

        invaders = []
        for enemy in enemy_states:
            is_pacman = enemy.is_pacman
            is_visible = enemy.get_position() is not None
            if is_pacman and is_visible:
                invaders.append(enemy)

        features["num_invaders"] = len(invaders)

        if len(invaders) > 0:
            distances = []
            for inv in invaders:
                dist = self.get_maze_distance(my_position, inv.get_position())
                distances.append(dist)

            features["invader_distance"] = min(distances)
            
            invaders_in_our_territory = []
            for inv in invaders:
                if self.is_in_own_territory(inv.get_position()):
                    invaders_in_our_territory.append(inv)
            
            if len(invaders_in_our_territory) > 0:
                carrying_amounts = [inv.num_carrying for inv in invaders_in_our_territory]
                max_carrying = max(carrying_amounts)
                features["max_invader_carrying"] = max_carrying
                
                dangerous_invaders = []
                for inv in invaders_in_our_territory:
                    if inv.num_carrying > 0:
                        dangerous_invaders.append(inv)
                
                if dangerous_invaders:
                    def sort_key(inv):
                        food_amount = inv.num_carrying
                        distance = self.get_maze_distance(my_position, inv.get_position())
                        return (food_amount, -distance)
                    
                    dangerous_invaders_sorted = sorted(dangerous_invaders, key=sort_key, reverse=True)
                    most_dangerous = dangerous_invaders_sorted[0]
                    features["dangerous_invader_distance"] = self.get_maze_distance(my_position, most_dangerous.get_position())
                    features["dangerous_invader_carrying"] = most_dangerous.num_carrying
               
                else:
                    features["dangerous_invader_distance"] = 0
                    features["dangerous_invader_carrying"] = 0
            
            else:
                features["max_invader_carrying"] = 0
                features["dangerous_invader_distance"] = 0
                features["dangerous_invader_carrying"] = 0
        
        else:
            features["max_invader_carrying"] = 0
            features["dangerous_invader_distance"] = 0
            features["dangerous_invader_carrying"] = 0


        # INVISIBLE ENEMYES
        features["invisible_enemy_proximity"] = 0

        agent_distances = game_state.get_agent_distances()
        if agent_distances is not None:
            enemy_indices = self.get_opponents(game_state)
            
            invisible_enemy_distances = []
            for enemy_idx in enemy_indices:
                enemy_state = game_state.get_agent_state(enemy_idx)
                is_visible = enemy_state.get_position() is not None
                noisy_distance = agent_distances[enemy_idx] if enemy_idx < len(agent_distances) else None
                
                # we consider enemies in 5-12 tiles
                if (not is_visible and noisy_distance is not None and 5 < noisy_distance < 12):
                    invisible_enemy_distances.append(noisy_distance)
            
            if invisible_enemy_distances:
                min_invisible_distance = min(invisible_enemy_distances)
                features["invisible_enemy_proximity"] = 1.0 / (min_invisible_distance + 1)


        if action == Directions.STOP:
            features["stop"] = 1

        reverse_direction = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]

        if action == reverse_direction:
            features["reverse"] = 1


        capsules = self.get_capsules(game_state)
        if capsules:
            capsule_distances = []
            for capsule_pos in capsules:
                dist = self.get_maze_distance(my_position, capsule_pos)
                capsule_distances.append(dist)
            features['capsule_distance'] = min(capsule_distances)
        
        enemy_indices = self.get_opponents(successor)
        enemies = []
        for idx in enemy_indices:
            enemy = successor.get_agent_state(idx)
            enemies.append(enemy)
        
        invaders = []
        for enemy in enemies:
            is_pacman = enemy.is_pacman
            is_visible = enemy.get_position() is not None
            if is_pacman and is_visible:
                invaders.append(enemy)
        
        features['opponent_scared'] = 0
        features['scared_timer'] = 0
        features['flee_from_scared_pacman'] = 0
        features['distance_to_scared_pacman'] = 0
        
        if len(invaders) > 0:
            for invader in invaders:
                scared_timer = invader.scared_timer
                if scared_timer > 0:
                    features['opponent_scared'] = 1
                    features['scared_timer'] = scared_timer
                    invader_pos = invader.get_position()
                    if invader_pos is not None and my_position is not None:
                        distance_to_scared = self.get_maze_distance(my_position, invader_pos)
                        features['distance_to_scared_pacman'] = distance_to_scared
                        if distance_to_scared < 8: 
                            features['flee_from_scared_pacman'] = 1.0 / (distance_to_scared + 1)
                    break

        has_visible_invaders = features.get('num_invaders', 0) > 0
        has_invisible_enemies = features.get('invisible_enemy_proximity', 0) > 0
        has_enemies_detected = has_visible_invaders or has_invisible_enemies
        
        is_ghost = not my_state.is_pacman
        should_patrol = is_ghost and not has_enemies_detected
        
        if should_patrol:
            dist_to_boundary = self.distance_to_boundary(my_position)
            features['distance_to_boundary'] = dist_to_boundary
            
            if dist_to_boundary <= 3:
                features['near_boundary'] = 1
            else:
                features['near_boundary'] = 0
            
            current_pos = game_state.get_agent_state(self.index).get_position()
            if current_pos is not None:
                dx = my_position[0] - current_pos[0]
                dy = my_position[1] - current_pos[1]
                
                is_vertical = (abs(dy) > abs(dx) and abs(dx) <= 1)
                if is_vertical:
                    features['vertical_movement'] = 1
                else:
                    features['vertical_movement'] = 0
            else:
                features['vertical_movement'] = 0
        else:
            features['distance_to_boundary'] = 0
            features['near_boundary'] = 0
            features['vertical_movement'] = 0


        # EVOIT CICLIC MOVES
        features["recent_position_penalty"] = 0
        
        if len(self.position_history) >= 4:
            recent_positions = self.position_history[-4:]
            unique_positions = set(recent_positions)

            if len(unique_positions) <= 2:
                if my_position in recent_positions:
                    count = recent_positions.count(my_position)
                    features["recent_position_penalty"] = count * 2
            elif len(unique_positions) == 3:
                if my_position in recent_positions:
                    features["recent_position_penalty"] = 1

        return features


    def get_weights(self, game_state, action):
        features = self.get_features(game_state, action)

        scared_timer = features.get('scared_timer', 0)
        distance_to_scared = features.get('distance_to_scared_pacman', 999)
        flee_weight = features.get('flee_from_scared_pacman', 0)
        
        should_flee = (scared_timer > 0 and distance_to_scared < 10)
        
        if should_flee:
            return {
                'invader_distance': -1500, 
                'flee_from_scared_pacman': -3000 * flee_weight,
                'distance_to_scared_pacman': -500, 
                'stop': -500,
                'reverse': -1,
                'on_defense': 0,
                'num_invaders': 0,  
                'on_food_as_ghost': -500,
                'distance_to_boundary': 100,  
                'near_boundary': 200,  
                'dangerous_invader_distance': 0,
                'dangerous_invader_carrying': 0,
                'invisible_enemy_proximity': 0,
                'recent_position_penalty': -30,
                'capsule_distance': 0,
                'vertical_movement': 0
            }
        
        capsule_distance = features.get('capsule_distance', 0)
        if capsule_distance < 5:
            capsule_prevention_penalty = -10
        else:
            capsule_prevention_penalty = 0
        
        has_visible_invaders = features.get('num_invaders', 0) > 0
        has_invisible_enemies = features.get('invisible_enemy_proximity', 0) > 0
        
        if has_visible_invaders:

            dangerous_carrying = features.get('dangerous_invader_carrying', 0)
            has_dangerous_invader = dangerous_carrying >= 3
            
            if has_dangerous_invader:
                food_priority_multiplier = dangerous_carrying
                invisible_penalty = -5 if has_invisible_enemies else 0
                
                return {
                    'num_invaders': -1000,
                    'on_defense': 100,
                    'invader_distance': -10,
                    'dangerous_invader_distance': -10 * food_priority_multiplier,
                    'dangerous_invader_carrying': -50 * food_priority_multiplier,
                    'invisible_enemy_proximity': invisible_penalty,
                    'recent_position_penalty': -30,
                    'capsule_distance': capsule_prevention_penalty,
                    'stop': -100,
                    'reverse': -2,
                    'distance_to_boundary': 0,
                    'near_boundary': 0,
                    'vertical_movement': 0,
                    'on_food_as_ghost': -500
                }
            else:
                invisible_penalty = -5 if has_invisible_enemies else 0
                
                return {
                    'num_invaders': -1000,
                    'on_defense': 100,
                    'invader_distance': -10,
                    'dangerous_invader_distance': 0,
                    'dangerous_invader_carrying': 0,
                    'invisible_enemy_proximity': invisible_penalty,
                    'recent_position_penalty': -30,
                    'capsule_distance': capsule_prevention_penalty,
                    'stop': -100,
                    'reverse': -2,
                    'distance_to_boundary': 0,
                    'near_boundary': 0,
                    'vertical_movement': 0,
                    'on_food_as_ghost': -500
                }
            
        elif has_invisible_enemies:
            return {
                'num_invaders': -1000,
                'on_defense': 100,
                'invader_distance': 0,
                'dangerous_invader_distance': 0,
                'dangerous_invader_carrying': 0,
                'invisible_enemy_proximity': -5,
                'recent_position_penalty': -30,
                'capsule_distance': capsule_prevention_penalty,
                'stop': -100,
                'reverse': -2,
                'distance_to_boundary': 0,
                'near_boundary': 0,
                'vertical_movement': 0,
                'on_food_as_ghost': -500
            }
        
        else:
            return {
                'num_invaders': -1000,
                'on_defense': 100,
                'invader_distance': 0,
                'dangerous_invader_distance': 0,
                'dangerous_invader_carrying': 0,
                'invisible_enemy_proximity': 0,
                'recent_position_penalty': -40,
                'distance_to_boundary': -3,
                'near_boundary': 25,
                'vertical_movement': 15,
                'capsule_distance': capsule_prevention_penalty,
                'stop': -100,
                'reverse': -2,
                'on_food_as_ghost': -500
            }