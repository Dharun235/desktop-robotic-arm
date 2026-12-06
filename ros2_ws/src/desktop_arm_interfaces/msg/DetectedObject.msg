# One object seen by the wrist camera. Frame: world (arm base on the riser, facing +x).
string label                    # the user's words for it, or "object" when unnamed
string kind                     # object (graspable) or flat (dish, mat: a place target)
geometry_msgs/Point top_center  # footprint centre at the top height, m
float32 width                   # narrow footprint side (the gripper closes across it), m
float32 length                  # long footprint side, m
float32 height                  # own height (top minus what it stands on), m
float32 yaw                     # direction the gripper closes, rad
