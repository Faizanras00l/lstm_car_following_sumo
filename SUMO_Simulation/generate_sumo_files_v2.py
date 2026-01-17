import os
import subprocess
import sys
import random

def create_sumo_files_v2():
    # 1. Nodes File (Priority intersections)
    nodes_content = """<nodes>
    <node id="center" x="0" y="0" type="priority"/>
    <node id="n" x="0" y="250" type="priority"/>
    <node id="s" x="0" y="-250" type="priority"/>
    <node id="e" x="250" y="0" type="priority"/>
    <node id="w" x="-250" y="0" type="priority"/>
    <node id="nn" x="0" y="500"/>
    <node id="ss" x="0" y="-500"/>
    <node id="ee" x="500" y="0"/>
    <node id="ww" x="-500" y="0"/>
</nodes>
"""
    with open("v2.nod.xml", "w") as f:
        f.write(nodes_content)

    # 2. Edges File
    edges_content = """<edges>
    <edge id="n2c" from="n" to="center" numLanes="3" speed="13.89"/>
    <edge id="s2c" from="s" to="center" numLanes="3" speed="13.89"/>
    <edge id="e2c" from="e" to="center" numLanes="3" speed="13.89"/>
    <edge id="w2c" from="w" to="center" numLanes="3" speed="13.89"/>
    <edge id="c2n" from="center" to="n" numLanes="3" speed="13.89"/>
    <edge id="c2s" from="center" to="s" numLanes="3" speed="13.89"/>
    <edge id="c2e" from="center" to="e" numLanes="3" speed="13.89"/>
    <edge id="c2w" from="center" to="w" numLanes="3" speed="13.89"/>
    
    <edge id="nn2n" from="nn" to="n" numLanes="3" speed="22.22"/>
    <edge id="n2nn" from="n" to="nn" numLanes="3" speed="22.22"/>
    <edge id="ss2s" from="ss" to="s" numLanes="3" speed="22.22"/>
    <edge id="s2ss" from="s" to="ss" numLanes="3" speed="22.22"/>
    <edge id="ee2e" from="ee" to="e" numLanes="3" speed="22.22"/>
    <edge id="e2ee" from="e" to="ee" numLanes="3" speed="22.22"/>
    <edge id="ww2w" from="ww" to="w" numLanes="3" speed="22.22"/>
    <edge id="w2ww" from="w" to="ww" numLanes="3" speed="22.22"/>
    
    <edge id="loop_ne" from="nn" to="ee" numLanes="3" speed="22.22" shape="0,500 350,350 500,0"/>
    <edge id="loop_es" from="ee" to="ss" numLanes="3" speed="22.22" shape="500,0 350,-350 0,-500"/>
    <edge id="loop_sw" from="ss" to="ww" numLanes="3" speed="22.22" shape="0,-500 -350,-350 -500,0"/>
    <edge id="loop_wn" from="ww" to="nn" numLanes="3" speed="22.22" shape="-500,0 -350,350 0,500"/>
</edges>
"""
    with open("v2.edg.xml", "w") as f:
        f.write(edges_content)

    # 3. Use netconvert
    try:
        subprocess.run([
            "netconvert", 
            "--node-files=v2.nod.xml", 
            "--edge-files=v2.edg.xml", 
            "--output-file=v2.net.xml",
            "--roundabouts.guess", "true",
            "--no-internal-links", "false"
        ], check=True)
    except Exception as e:
        print(f"Error running netconvert: {e}")
        return

    create_routes_v2()
    create_config_v2()
    create_view_settings()

    for f in ["v2.nod.xml", "v2.edg.xml"]:
        if os.path.exists(f): os.remove(f)

def create_routes_v2():
    # Randomize Density 100-180
    total_cars = random.randint(100, 180)
    print(f"Generating v2.rou.xml with {total_cars} randomized vehicles...")
    
    # The full sequence of edges in the circuit
    edges = ["ss2s", "s2c", "c2n", "n2nn", "loop_ne", "ee2e", "e2c", "c2w", "w2ww", "loop_wn", "nn2n", "n2c", "c2s", "s2ss", "loop_sw", "ww2w", "w2c", "c2e", "e2ee", "loop_es"]
    
    # Randomize AI Start Position
    ai_start_idx = random.randint(0, len(edges)-1)
    ai_route = edges[ai_start_idx:] + edges[:ai_start_idx]
    
    routes_xml = [f"""<routes>
    <vType id="ai_car" length="5.0" minGap="2.5" maxSpeed="33.0" guiShape="passenger" color="green"
           laneChangeModel="LC2013" lcStrategic="1.0" lcCooperative="1.0" lcSpeedGain="1.0" lcKeepRight="1.0" 
           lcMaxSpeedLatStanding="0.1" lcPushy="0"/>
    
    <vType id="traffic_car_base" length="5.0" minGap="2.5" guiShape="passenger"
           laneChangeModel="LC2013" lcStrategic="1.0" lcCooperative="1.0" lcSpeedGain="1.0" lcKeepRight="0.0"
           lcMaxSpeedLatStanding="0.1"/>
"""]

    # Collect all vehicles to sort them by depart time
    all_vehicles = []
    
    # AI Car
    ai_xml = (f'    <vehicle id="ai_follower" type="ai_car" depart="0.0" color="green" departLane="1">\n'
              f'        <route edges="{" ".join(ai_route)}" repeat="200" />\n'
              f'    </vehicle>')
    all_vehicles.append((0.0, ai_xml))

    # Staggered Traffic Distribution
    for i in range(total_cars):
        edge_start_idx = i % len(edges)
        car_route = edges[edge_start_idx:] + edges[:edge_start_idx]
        car_route_str = " ".join(car_route)
        
        max_spd = random.uniform(15.0, 35.0)
        accel = random.uniform(1.5, 3.5)
        # Randomize depart time slightly to fill the map over 10-20 seconds
        depart_time = random.uniform(0.0, 20.0) 
        
        car_id = f"traffic_{i}"
        color = f"{random.random():.1f},{random.random():.1f},{random.random():.1f}"
        
        veh_xml = (f'    <vehicle id="{car_id}" type="traffic_car_base" depart="{depart_time:.1f}" color="{color}" departLane="random" maxSpeed="{max_spd:.1f}" accel="{accel:.1f}">\n'
                   f'        <route edges="{car_route_str}" repeat="200" />\n'
                   f'    </vehicle>')
        all_vehicles.append((depart_time, veh_xml))

    # Sort by depart time
    all_vehicles.sort(key=lambda x: x[0])
    
    for _, xml in all_vehicles:
        routes_xml.append(xml)

    routes_xml.append("</routes>")
    
    with open("v2.rou.xml", "w") as f:
        f.write("\n".join(routes_xml))

def create_config_v2():
    print("Generating simulation_v2.sumocfg...")
    content = """<configuration>
    <input>
        <net-file value="v2.net.xml"/>
        <route-files value="v2.rou.xml"/>
        <gui-settings-file value="view_settings.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="2000"/>
        <step-length value="0.1"/>
    </time>
    <gui_only>
        <start value="true"/>
    </gui_only>
</configuration>
"""
    with open("simulation_v2.sumocfg", "w") as f:
        f.write(content)

def create_view_settings():
    print("Generating view_settings.xml...")
    content = """<viewsettings>
    <viewport x="0" y="0" zoom="300"/>
    <scheme name="real world">
        <opengl opengl_antialias="true"/>
        <background backgroundColor="52,52,52" showGrid="false"/>
        <edges laneWidth="3.2" showLaneDirection="false" showRoadMarkings="true" />
        <vehicles vehicleSize="1.0" vehicleQuality="3" showBlinker="true" showMinGap="false" />
        <junctions drawFill="true" drawOutline="true" showTLS="true" />
    </scheme>
</viewsettings>
"""
    with open("view_settings.xml", "w") as f:
        f.write(content)

if __name__ == "__main__":
    create_sumo_files_v2()
    print("Version 2 files generated successfully.")
