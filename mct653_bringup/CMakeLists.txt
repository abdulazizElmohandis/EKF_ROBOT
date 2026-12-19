cmake_minimum_required(VERSION 3.0.2)
project(mct653_bringup)

find_package(catkin REQUIRED)
catkin_package()

catkin_install_python(PROGRAMS
  scripts/param_snapshot.py
  scripts/start_when_ready.py
  scripts/run_experiment.py
  scripts/bag_to_csv.py
  scripts/evaluate.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

install(DIRECTORY config launch rviz DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
