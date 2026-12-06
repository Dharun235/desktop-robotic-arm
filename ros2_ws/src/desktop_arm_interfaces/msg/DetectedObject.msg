# One object seen by the overhead camera. Frame: world (arm base on the riser, facing +x).
string color                    # red, orange, yellow, green, blue, purple, white
string kind                     # block, cylinder or plate
geometry_msgs/Point top_center  # centre of the top face, m
float32 width                   # footprint width (block side or cylinder diameter), m
float32 height                  # own height (top minus what it stands on), m
float32 yaw                     # block face direction, rad (0 for round objects)
