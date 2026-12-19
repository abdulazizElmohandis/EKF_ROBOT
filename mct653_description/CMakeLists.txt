cmake_minimum_required(VERSION 3.0.2)
project(mct653_description)

find_package(catkin REQUIRED)
catkin_package()

install(DIRECTORY config launch urdf worlds
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
