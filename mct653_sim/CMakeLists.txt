cmake_minimum_required(VERSION 3.0.2)
project(mct653_sim)

find_package(catkin REQUIRED COMPONENTS message_generation std_msgs)

catkin_python_setup()

add_message_files(FILES GpsOutageStatus.msg)
generate_messages(DEPENDENCIES std_msgs)

catkin_package(CATKIN_DEPENDS message_runtime std_msgs)

catkin_install_python(PROGRAMS
  scripts/sensor_noise_node.py
  scripts/trajectory_follower.py
  scripts/path_visualizer.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

install(DIRECTORY config launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})

# Unit tests (no ROS master needed):  python3 -m unittest discover -s test -v
