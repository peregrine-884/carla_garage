#!/usr/bin/env python

# Copyright (c) 2019 Intel Corporation
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
This module provides Challenge routes as standalone scenarios
"""

from __future__ import print_function

import glob
import json
import os
import random
import sys
import importlib
import inspect
import py_trees
import traceback
import numpy as np

import carla
from agents.navigation.local_planner import RoadOption

from srunner.scenarioconfigs.scenario_configuration import ActorConfigurationData
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from srunner.scenariomanager.scenarioatomics.atomic_behaviors import ScenarioTriggerer, Idle
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import WaitForBlackboardVariable
from srunner.scenariomanager.scenarioatomics.atomic_criteria import (CollisionTest,
                                                                     InRouteTest,
                                                                     RouteCompletionTest,
                                                                     OutsideRouteLanesTest,
                                                                     RunningRedLightTest,
                                                                     RunningStopTest,
                                                                     ActorBlockedTest,
                                                                     MinimumSpeedRouteTest)

from srunner.scenarios.basic_scenario import BasicScenario
from srunner.scenarios.background_activity import BackgroundBehavior
from srunner.scenariomanager.weather_sim import RouteWeatherBehavior
from srunner.scenariomanager.lights_sim import RouteLightsBehavior
from srunner.scenariomanager.timer import RouteTimeoutBehavior

from leaderboard.utils.route_parser import RouteParser, DIST_THRESHOLD
from leaderboard.utils.route_manipulation import interpolate_trajectory

import leaderboard.utils.parked_vehicles as parked_vehicles

# Background vehicles per town of the Leaderboard 1.0 route scenario (its default branch, no BENCHMARK set): the
# number placed is random.randint(amount, 2 * amount). Copied from the leaderboard_1-research branch of this fork,
# leaderboard/leaderboard/scenarios/route_scenario_local.py.
TOWN_TRAFFIC_AMOUNT = {
    'Town01': 130,
    'Town02': 60,
    'Town03': 135,
    'Town04': 190,
    'Town05': 120,
    'Town06': 155,
    'Town07': 60,
    'Town08': 180,
    'Town09': 300,
    'Town10HD': 80,
}

# Towns without a Leaderboard 1.0 amount (the large towns): vehicles are placed only around the route, at the density of
# the Town05 evaluation. Town05 places random.randint(120, 240) vehicles; 120 = 0.40 x its 302 spawn points (the other
# towns of the table: 0.36 - 0.59). Here base = ROUTE_AREA_SPAWN_SHARE x the spawn places (duplicates counted once)
# within ROUTE_AREA_RADIUS_M of the route, and random.randint(base, 2 * base) of those places are used. The whole town at that share would be
# 4,000 - 5,000 vehicles in Town12 / Town13 (workspace PLAN.md 2026-11-22, restart item C6).
ROUTE_AREA_TOWNS = ('Town12', 'Town13')
ROUTE_AREA_RADIUS_M = 400.0
ROUTE_AREA_SPAWN_SHARE = 0.40


def background_traffic_mode():
    """
    How the background traffic of a route is created.

    Research switch BACKGROUND_TRAFFIC (environment variable):
      unset / 'around_ego' : the Background Activity of Leaderboard 2.0, which keeps vehicles around the ego
                             (the behaviour before this switch existed)
      'town'               : as the Leaderboard 1.0 route scenario: a fixed number of Traffic Manager vehicles of
                             any 'vehicle.*' blueprint on random spawn points of the whole town, and no Background
                             Activity. For routes without scenarios (the scenarios rely on the Background Activity).
      'none'               : no background vehicles at all and no Background Activity; routes without scenarios
                             only (the no-traffic collection of 2026-12-06: the ego drives alone).
    The evaluator recreates the traffic manager after the town is loaded in the 'town' mode (leaderboard_evaluator_local).
    """
    mode = os.environ.get('BACKGROUND_TRAFFIC', 'around_ego').strip().lower()
    if mode in ('', 'around_ego'):
        return 'around_ego'
    if mode in ('town', 'none'):
        return mode
    raise ValueError("BACKGROUND_TRAFFIC must be 'around_ego', 'town' or 'none', got '{}'".format(mode))


def traffic_control_mode():
    """
    Research switch TRAFFIC_CONTROL (environment variable):
      unset / 'on' : traffic lights cycle, the expert obeys lights and stop signs, red-light and stop infractions count
                     (the behaviour before this switch existed)
      'off'        : the evaluator turns every traffic light of the town green and freezes it at the start of each
                     route, the expert (team_code/autopilot.py) ignores lights and stop signs, and the route has no
                     red-light or stop-sign criterion. The light and sign meshes stay in the images (lights show green).
    """
    mode = os.environ.get('TRAFFIC_CONTROL', 'on').strip().lower()
    if mode in ('', 'on'):
        return 'on'
    if mode == 'off':
        return 'off'
    raise ValueError("TRAFFIC_CONTROL must be 'on' or 'off', got '{}'".format(mode))


def parked_vehicles_mode():
    """
    Research switch PARKED_VEHICLES (environment variable):
      unset / 'on' : as Leaderboard 2.0, parked cars (static.prop.mesh of leaderboard.utils.parked_vehicles; only Town12
                     and Town13 have slots) are spawned near the ego along the route (the behaviour before this switch)
      'off'        : no parked car is spawned, and the evaluator (leaderboard_evaluator_local.py) hides the vehicle-like
                     environment objects built into the map (Car, Truck, Bus, Motorcycle, Bicycle, Rider, Train)
    """
    mode = os.environ.get('PARKED_VEHICLES', 'on').strip().lower()
    if mode in ('', 'on'):
        return 'on'
    if mode == 'off':
        return 'off'
    raise ValueError("PARKED_VEHICLES must be 'on' or 'off', got '{}'".format(mode))


class RouteScenario(BasicScenario):

    """
    Implementation of a RouteScenario, i.e. a scenario that consists of driving along a pre-defined route,
    along which several smaller scenarios are triggered
    """

    category = "RouteScenario"
    INIT_THRESHOLD = 500 # Runtime initialization trigger distance to ego (m)
    PARKED_VEHICLES_INIT_THRESHOLD = INIT_THRESHOLD - 50 # Runtime initialization trigger distance to parked vehicles (m)

    def __init__(self, world, config, debug_mode=0, criteria_enable=True):
        """
        Setup all relevant parameters and create scenarios along route
        """
        self.client = CarlaDataProvider.get_client()
        self.config = config
        self.route = self._get_route(config)
        self.world = world
        self.map = CarlaDataProvider.get_map()
        self.timeout = 10000

        self.all_scenario_classes = None
        self.ego_data = None

        self.scenario_triggerer = None
        self.behavior_node = None # behavior node created by _create_behavior()
        self.criteria_node = None # criteria node created by _create_test_criteria()

        self.list_scenarios = []
        self.occupied_parking_locations = []
        self.available_parking_locations = []

        scenario_configurations = self._filter_scenarios(config.scenario_configs)
        self.scenario_configurations = scenario_configurations
        self.missing_scenario_configurations = scenario_configurations.copy()

        ego_vehicle = self._spawn_ego_vehicle()
        if ego_vehicle is None:
            raise ValueError("Shutting down, couldn't spawn the ego vehicle")

        if debug_mode>0:
            self._draw_waypoints(self.route, vertical_shift=0.1, size=0.1, downsample=10)

        self._parked_ids = []
        self._get_parking_slots()
        if parked_vehicles_mode() == 'off':
            print("PARKED_VEHICLES=off: {} parking slots near the route left empty".format(len(self.available_parking_locations)), flush=True)
            self.available_parking_locations = []

        super(RouteScenario, self).__init__(
            config.name, [ego_vehicle], config, world, debug_mode > 3, False, criteria_enable
        )

        # Do it after the 'super', as we need the behavior and criteria tree to be initialized
        self.build_scenarios(ego_vehicle, debug=debug_mode > 0)

        # Set runtime init mode. Do this after the first set of scenarios has been initialized!
        CarlaDataProvider.set_runtime_init_mode(True)

    def _get_route(self, config):
        """
        Gets the route from the configuration, interpolating it to the desired density,
        saving it to the CarlaDataProvider and sending it to the agent

        Parameters:
        - world: CARLA world
        - config: Scenario configuration (RouteConfiguration)
        - debug_mode: boolean to decide whether or not the route poitns are printed
        """

        # Prepare route's trajectory (interpolate and add the GPS route)
        self.gps_route, self.route = interpolate_trajectory(config.keypoints)
        self._save_interpolated_route(config)
        return self.route

    def _save_interpolated_route(self, config):
        """Save the dense route used by the route scenario for downstream validation."""
        run_info_dir = os.environ.get("RUN_INFO_DIR")
        if not run_info_dir:
            return

        def serialize_transform(transform):
            return {
                "location": {
                    "x": float(transform.location.x),
                    "y": float(transform.location.y),
                    "z": float(transform.location.z),
                },
                "rotation": {
                    "roll": float(transform.rotation.roll),
                    "pitch": float(transform.rotation.pitch),
                    "yaw": float(transform.rotation.yaw),
                },
            }

        def road_option_name(option):
            return getattr(option, "name", str(option))

        scenario_records = []
        for scenario_config in config.scenario_configs:
            scenario_records.append({
                "name": scenario_config.name,
                "type": scenario_config.type,
                "trigger_points": [
                    serialize_transform(trigger_point)
                    for trigger_point in scenario_config.trigger_points
                ],
                "other_parameters": dict(getattr(scenario_config, "other_parameters", {})),
            })

        payload = {
            "town": config.town,
            "name": config.name,
            "keypoints": [
                {
                    "x": float(location.x),
                    "y": float(location.y),
                    "z": float(location.z),
                }
                for location in config.keypoints
            ],
            "route": [
                {
                    "index": index,
                    "road_option": road_option_name(road_option),
                    **serialize_transform(transform),
                }
                for index, (transform, road_option) in enumerate(self.route)
            ],
            "gps_route": [
                {
                    "index": index,
                    "road_option": road_option_name(road_option),
                    "gps": {
                        "lat": float(gps_point["lat"]),
                        "lon": float(gps_point["lon"]),
                        "z": float(gps_point["z"]),
                    },
                }
                for index, (gps_point, road_option) in enumerate(self.gps_route)
            ],
            "scenarios": scenario_records,
        }

        try:
            os.makedirs(run_info_dir, exist_ok=True)
            with open(os.path.join(run_info_dir, "interpolated_route.json"), "w", encoding="utf-8") as route_file:
                json.dump(payload, route_file, indent=2)
        except OSError as exc:
            print(f"WARNING: Failed to save interpolated route: {exc}")

    def _filter_scenarios(self, scenario_configs):
        """
        Given a list of scenarios, filters out does that don't make sense to be triggered,
        as they are either too far from the route or don't fit with the route shape

        Parameters:
        - scenario_configs: list of ScenarioConfiguration
        """
        new_scenarios_config = []
        for scenario_number, scenario_config in enumerate(scenario_configs):
            trigger_point = scenario_config.trigger_points[0]
            if not RouteParser.is_scenario_at_route(trigger_point, self.route):
                print("WARNING: Ignoring scenario '{}' as it is too far from the route".format(scenario_config.name))
                continue

            scenario_config.route_var_name = "ScenarioRouteNumber{}".format(scenario_number)
            new_scenarios_config.append(scenario_config)

        return new_scenarios_config

    def _spawn_ego_vehicle(self):
        """Spawn the ego vehicle at the first waypoint of the route"""
        elevate_transform = self.route[0][0]
        elevate_transform.location.z += 0.5

        ego_vehicle = CarlaDataProvider.request_new_actor('vehicle.nissan.micra',
                                                          elevate_transform,
                                                          rolename='hero')
        if not ego_vehicle:
            return

        spectator = self.world.get_spectator()
        spectator.set_transform(carla.Transform(elevate_transform.location + carla.Location(z=50),
                                                    carla.Rotation(pitch=-90)))

        self.world.tick()

        return ego_vehicle

    def _get_parking_slots(self, max_distance=100, route_step=10):
        """Spawn parked vehicles."""

        def is_close(slot_location):
            for i in range(0, len(self.route), route_step):
                route_transform = self.route[i][0]
                if route_transform.location.distance(slot_location) < max_distance:
                    return True
            return False

        min_x, min_y = float('inf'), float('inf')
        max_x, max_y = float('-inf'), float('-inf')
        for route_transform, _ in self.route:
            min_x = min(min_x, route_transform.location.x - max_distance)
            min_y = min(min_y, route_transform.location.y - max_distance)
            max_x = max(max_x, route_transform.location.x + max_distance)
            max_y = max(max_y, route_transform.location.y + max_distance)

        # Occupied parking locations
        occupied_parking_locations = []
        for scenario in self.list_scenarios:
            occupied_parking_locations.extend(scenario.get_parking_slots())

        available_parking_locations = []
        map_name = self.map.name.split('/')[-1]
        available_parking_locations = getattr(parked_vehicles, map_name, [])

        # Exclude parking slots that are too far from the route
        for slot in available_parking_locations:
            slot_transform = carla.Transform(
                location=carla.Location(slot["location"][0], slot["location"][1], slot["location"][2]),
                rotation=carla.Rotation(slot["rotation"][0], slot["rotation"][1], slot["rotation"][2])
            )

            in_area = (min_x < slot_transform.location.x < max_x) and (min_y < slot_transform.location.y < max_y)
            close_to_route = is_close(slot_transform.location)
            if not in_area or not close_to_route:
                available_parking_locations.remove(slot)
                continue

        self.available_parking_locations = available_parking_locations

    def spawn_parked_vehicles(self, ego_vehicle, max_scenario_distance=10):
        """Spawn parked vehicles."""
        def is_close(slot_location, ego_location):
            return slot_location.distance(ego_location) < self.PARKED_VEHICLES_INIT_THRESHOLD
        def is_free(slot_location):
            for occupied_slot in self.occupied_parking_locations:
                if slot_location.distance(occupied_slot) < max_scenario_distance:
                    return False
            return True

        new_parked_vehicles = []

        ego_location = CarlaDataProvider.get_location(ego_vehicle)
        if ego_location is None:
            return

        for slot in self.available_parking_locations:
            slot_transform = carla.Transform(
                location=carla.Location(slot["location"][0], slot["location"][1], slot["location"][2]),
                rotation=carla.Rotation(slot["rotation"][0], slot["rotation"][1], slot["rotation"][2])
            )

            # Add all vehicles that are close to the ego and in a free space
            if is_close(slot_transform.location, ego_location) and is_free(slot_transform.location):
                mesh_bp = CarlaDataProvider.get_world().get_blueprint_library().filter("static.prop.mesh")[0]
                mesh_bp.set_attribute("mesh_path", slot["mesh"])
                mesh_bp.set_attribute("scale", "0.9")
                new_parked_vehicles.append(carla.command.SpawnActor(mesh_bp, slot_transform))
                self.available_parking_locations.remove(slot)

        # Add the actors to _parked_ids
        for response in CarlaDataProvider.get_client().apply_batch_sync(new_parked_vehicles):
            if not response.error:
                self._parked_ids.append(response.actor_id)

    # pylint: disable=no-self-use
    def _draw_waypoints(self, waypoints, vertical_shift, size, downsample=1):
        """
        Draw a list of waypoints at a certain height given in vertical_shift.
        """
        for i, w in enumerate(waypoints):
            if i % downsample != 0:
                continue

            wp = w[0].location + carla.Location(z=vertical_shift)

            if w[1] == RoadOption.LEFT:  # Yellow
                color = carla.Color(128, 128, 0)
            elif w[1] == RoadOption.RIGHT:  # Cyan
                color = carla.Color(0, 128, 128)
            elif w[1] == RoadOption.CHANGELANELEFT:  # Orange
                color = carla.Color(128, 32, 0)
            elif w[1] == RoadOption.CHANGELANERIGHT:  # Dark Cyan
                color = carla.Color(0, 32, 128)
            elif w[1] == RoadOption.STRAIGHT:  # Gray
                color = carla.Color(64, 64, 64)
            else:  # LANEFOLLOW
                color = carla.Color(0, 128, 0)  # Green

            self.world.debug.draw_point(wp, size=size, color=color, life_time=self.timeout)

        self.world.debug.draw_point(waypoints[0][0].location + carla.Location(z=vertical_shift), size=2*size,
                                    color=carla.Color(0, 0, 128), life_time=self.timeout)
        self.world.debug.draw_point(waypoints[-1][0].location + carla.Location(z=vertical_shift), size=2*size,
                                    color=carla.Color(128, 128, 128), life_time=self.timeout)

    def get_all_scenario_classes(self):
        """
        Searches through the 'scenarios' folder for all the Python classes
        """
        # Path of all scenario at "srunner/scenarios" folder
        scenarios_list = glob.glob("{}/srunner/scenarios/*.py".format(os.getenv('SCENARIO_RUNNER_ROOT', "./")))

        all_scenario_classes = {}

        for scenario_file in scenarios_list:

            # Get their module
            module_name = os.path.basename(scenario_file).split('.')[0]
            sys.path.insert(0, os.path.dirname(scenario_file))
            scenario_module = importlib.import_module(module_name)

            # And their members of type class
            for member in inspect.getmembers(scenario_module, inspect.isclass):
                # TODO: Filter out any class that isn't a child of BasicScenario
                all_scenario_classes[member[0]] = member[1]

        return all_scenario_classes

    def build_scenarios(self, ego_vehicle, debug=False):
        """
        Initializes the class of all the scenarios that will be present in the route.
        If a class fails to be initialized, a warning is printed but the route execution isn't stopped
        """
        new_scenarios = []

        if self.all_scenario_classes is None:
            self.all_scenario_classes = self.get_all_scenario_classes()
        if self.ego_data is None:
            self.ego_data = ActorConfigurationData(ego_vehicle.type_id, ego_vehicle.get_transform(), 'hero')

        # Part 1. Check all scenarios that haven't been initialized, starting them if close enough to the ego vehicle
        for scenario_config in self.missing_scenario_configurations:
            scenario_config.ego_vehicles = [self.ego_data]
            scenario_config.route = self.route

            try:
                scenario_class = self.all_scenario_classes[scenario_config.type]
                trigger_location = scenario_config.trigger_points[0].location

                ego_location = CarlaDataProvider.get_location(ego_vehicle)
                if ego_location is None:
                    continue

                # Only init scenarios that are close to ego
                if trigger_location.distance(ego_location) < self.INIT_THRESHOLD:
                    scenario_instance = scenario_class(self.world, [ego_vehicle], scenario_config, timeout=self.timeout)

                    # Add new scenarios to list
                    self.list_scenarios.append(scenario_instance)
                    new_scenarios.append(scenario_instance)
                    self.missing_scenario_configurations.remove(scenario_config)

                    self.occupied_parking_locations.extend(scenario_instance.get_parking_slots())

                    if debug:
                        scenario_loc = scenario_config.trigger_points[0].location
                        debug_loc = self.map.get_waypoint(scenario_loc).transform.location + carla.Location(z=0.2)
                        self.world.debug.draw_point(
                            debug_loc, size=0.2, color=carla.Color(128, 0, 0), life_time=self.timeout
                        )
                        self.world.debug.draw_string(
                            debug_loc, str(scenario_config.name), draw_shadow=False,
                            color=carla.Color(0, 0, 128), life_time=self.timeout, persistent_lines=True
                        )

            except Exception as e:
                print(f"\033[93mSkipping scenario '{scenario_config.name}' due to setup error: {e}")
                if debug:
                    print(f"\n{traceback.format_exc()}")
                print("\033[0m", end="")
                self.missing_scenario_configurations.remove(scenario_config)
                continue

        # Part 2. Add their behavior onto the route's behavior tree
        for scenario in new_scenarios:

            # Add behavior
            if scenario.behavior_tree is not None:
                self.behavior_node.add_child(scenario.behavior_tree)
                self.scenario_triggerer.add_blackboard(
                    [scenario.config.route_var_name, scenario.config.trigger_points[0].location]
                )

            # Add the criteria criteria
            scenario_criteria = scenario.get_criteria()
            if len(scenario_criteria) == 0:
                continue

            self.criteria_node.add_child(
                self._create_criterion_tree(scenario, scenario_criteria)
            )

    # pylint: enable=no-self-use
    def _initialize_actors(self, config):
        """
        Set other_actors to the superset of all scenario actors
        """
        if background_traffic_mode() == 'none':
            if config.scenario_configs:
                raise ValueError("BACKGROUND_TRAFFIC=none is for routes without scenarios, this route has {}".format(
                    len(config.scenario_configs)))
            print("BACKGROUND_TRAFFIC=none: no background vehicles in {}".format(config.town), flush=True)
        if background_traffic_mode() == 'town':
            if config.scenario_configs:
                raise ValueError("BACKGROUND_TRAFFIC=town is for routes without scenarios, this route has {}".format(
                    len(config.scenario_configs)))
            if config.town not in TOWN_TRAFFIC_AMOUNT and config.town not in ROUTE_AREA_TOWNS:
                raise ValueError("BACKGROUND_TRAFFIC=town has no vehicle amount for {}".format(config.town))
            # The amount, the spawn points and the blueprints come from generators seeded here with the route's
            # traffic manager seed: the module-level `random` state at this point differed between two runs of the
            # same route and seed (138 and 194 vehicles in Town03, workspace PLAN.md 2026-11-21 23:1x).
            seed = CarlaDataProvider._random_seed  # pylint: disable=protected-access
            if config.town in ROUTE_AREA_TOWNS:
                along = [transform.location for transform, _ in self.route[::10]] + [self.route[-1][0].location]
                # Town12 / Town13 list most spawn points twice at the same place (nearest other spawn point: median
                # 0.0 m; Town05: 3.8 m). A place counts once and gets at most one vehicle (with the duplicates, 221 of
                # 427 vehicles could be spawned in the first trial).
                places, area = set(), []
                for sp in self.map.get_spawn_points():
                    key = (round(sp.location.x), round(sp.location.y), round(sp.location.z))
                    if key not in places and min(sp.location.distance(p) for p in along) <= ROUTE_AREA_RADIUS_M:
                        places.add(key)
                        area.append(sp)
                base_amount = int(round(ROUTE_AREA_SPAWN_SHARE * len(area)))
                amount = random.Random(seed).randint(base_amount, 2 * base_amount)
                CarlaDataProvider.set_random_seed(seed)
                CarlaDataProvider._rng.shuffle(area)  # pylint: disable=protected-access
                new_actors = CarlaDataProvider.request_new_batch_actors('vehicle.*',
                                                                        amount,
                                                                        area[:amount],
                                                                        autopilot=True,
                                                                        random_location=False,
                                                                        rolename='background')
                where = "within {:.0f} m of the route ({} spawn points)".format(ROUTE_AREA_RADIUS_M, len(area))
            else:
                base_amount = TOWN_TRAFFIC_AMOUNT[config.town]
                amount = random.Random(seed).randint(base_amount, 2 * base_amount)
                CarlaDataProvider.set_random_seed(seed)
                new_actors = CarlaDataProvider.request_new_batch_actors('vehicle.*',
                                                                        amount,
                                                                        carla.Transform(),
                                                                        autopilot=True,
                                                                        random_location=True,
                                                                        rolename='background')
                where = "over the town"
            if new_actors is None:
                raise Exception("Error: Unable to add the background activity, all spawn points were occupied")
            new_actors = [actor for actor in new_actors if actor is not None]
            print("BACKGROUND_TRAFFIC=town: {} requested (base {}), {} spawned in {} {}".format(
                amount, base_amount, len(new_actors), config.town, where), flush=True)
            self.other_actors.extend(new_actors)

        # Add all the actors of the specific scenarios to self.other_actors
        for scenario in self.list_scenarios:
            self.other_actors.extend(scenario.other_actors)

    def _create_behavior(self):
        """
        Creates a parallel behavior that runs all of the scenarios part of the route.
        These subbehaviors have had a trigger condition added so that they wait until
        the agent is close to their trigger point before activating.

        It also adds the BackgroundActivity scenario, which will be active throughout the whole route.
        This behavior never ends and the end condition is given by the RouteCompletionTest criterion.
        """
        scenario_trigger_distance = DIST_THRESHOLD  # Max trigger distance between route and scenario

        behavior = py_trees.composites.Parallel(name="Route Behavior",
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)

        self.behavior_node = behavior
        scenario_behaviors = []
        blackboard_list = []

        # Add the behavior that manages the scenario trigger conditions
        scenario_triggerer = ScenarioTriggerer(
            self.ego_vehicles[0], self.route, blackboard_list, scenario_trigger_distance)
        behavior.add_child(scenario_triggerer)  # Tick the ScenarioTriggerer before the scenarios

        # register var
        self.scenario_triggerer = scenario_triggerer

        # Add the Background Activity (not in the town-wide mode, whose vehicles are placed in _initialize_actors)
        if background_traffic_mode() == 'around_ego':
            behavior.add_child(BackgroundBehavior(self.ego_vehicles[0], self.route, name="BackgroundActivity"))

        behavior.add_children(scenario_behaviors)
        return behavior

    def _create_test_criteria(self):
        """
        Create the criteria tree. It starts with some route criteria (which are always active),
        and adds the scenario specific ones, which will only be active during their scenario
        """
        criteria = py_trees.composites.Parallel(name="Criteria",
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)

        self.criteria_node = criteria

        # End condition
        criteria.add_child(RouteCompletionTest(self.ego_vehicles[0], route=self.route))

        # 'Normal' criteria
        criteria.add_child(OutsideRouteLanesTest(self.ego_vehicles[0], route=self.route))
        criteria.add_child(CollisionTest(self.ego_vehicles[0], name="CollisionTest"))
        if traffic_control_mode() == 'on':
            criteria.add_child(RunningRedLightTest(self.ego_vehicles[0]))
            criteria.add_child(RunningStopTest(self.ego_vehicles[0]))
        criteria.add_child(MinimumSpeedRouteTest(self.ego_vehicles[0], self.route, checkpoints=4, name="MinSpeedTest"))

        # These stop the route early to save computational time
        criteria.add_child(InRouteTest(
            self.ego_vehicles[0], route=self.route, offroad_max=30, terminate_on_failure=True))
        criteria.add_child(ActorBlockedTest(
            self.ego_vehicles[0], min_speed=0.1, max_time=180.0, terminate_on_failure=True, name="AgentBlockedTest")
        )

        return criteria

    def _create_weather_behavior(self):
        """
        Create the weather behavior
        """
        if len(self.config.weather) == 1:
            return  # Just set the weather at the beginning and done
        return RouteWeatherBehavior(self.ego_vehicles[0], self.route, self.config.weather)

    def _create_lights_behavior(self):
        """
        Create the street lights behavior
        """
        return RouteLightsBehavior(self.ego_vehicles[0], 100)

    def _create_timeout_behavior(self):
        """
        Create the timeout behavior
        """
        return RouteTimeoutBehavior(self.ego_vehicles[0], self.route)

    def _initialize_environment(self, world):
        """
        Set the weather
        """
        # Set the appropriate weather conditions
        world.set_weather(self.config.weather[0][1])

    def _create_criterion_tree(self, scenario, criteria):
        """
        We can make use of the blackboard variables used by the behaviors themselves,
        as we already have an atomic that handles their (de)activation.
        The criteria will wait until that variable is active (the scenario has started),
        and will automatically stop when it deactivates (as the scenario has finished)
        """
        scenario_name = scenario.name
        var_name = scenario.config.route_var_name
        check_name = "WaitForBlackboardVariable: {}".format(var_name)

        criteria_tree = py_trees.composites.Sequence(name=scenario_name)
        criteria_tree.add_child(WaitForBlackboardVariable(var_name, True, False, name=check_name))

        scenario_criteria = py_trees.composites.Parallel(name=scenario_name,
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        for criterion in criteria:
            scenario_criteria.add_child(criterion)
        scenario_criteria.add_child(WaitForBlackboardVariable(var_name, False, None, name=check_name))

        criteria_tree.add_child(scenario_criteria)
        criteria_tree.add_child(Idle())  # Avoid the indiviual criteria stopping the simulation
        return criteria_tree

    def __del__(self):
        """
        Remove all actors upon deletion
        """
        try:
            if self.client and self._parked_ids:
                self.client.apply_batch_sync([carla.command.DestroyActor(x) for x in self._parked_ids], True)
                self._parked_ids = []
                if self.world is not None:
                    self.world.tick()
        except Exception as e:
            print("WARNING: failed to destroy parked vehicles during route cleanup: {}".format(e))

        try:
            self.remove_all_actors()
        except Exception as e:
            print("WARNING: failed to remove route actors during route cleanup: {}".format(e))
