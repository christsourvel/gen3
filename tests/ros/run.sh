#!/bin/bash
# The ros backend against ros2_kortex's fake hardware, in the gen3-ros image:
#   docker build -f docker/ros2_kortex.Dockerfile -t gen3-ros2-kortex .   # once
#   docker build -f docker/ros.Dockerfile -t gen3-ros .
#   docker run --rm -v "$PWD":/opt/gen3 gen3-ros bash /opt/gen3/tests/ros/run.sh
set -e
ros2 launch /opt/gen3/ros/arm.launch.py use_fake_hardware:=true > /tmp/arm_launch.log 2>&1 &
launch=$!
for i in $(seq 1 90); do
    if ros2 service list 2>/dev/null | grep -q '^/compute_cartesian_path$' \
       && ros2 control list_controllers 2>/dev/null | grep -q 'robotiq_gripper_controller.*active'; then
        break
    fi
    sleep 1
done
ros2 control list_controllers
status=0
# ROS's own pytest plugins (launch_testing) take ordinary test modules for theirs and
# collect nothing from them: load none.
cd /opt/gen3 && GEN3_ROS_FAKE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    python3 -m pytest -q -p no:cacheprovider tests/ros "$@" || status=$?
if [ $status -ne 0 ]; then
    echo "---- launch log (errors) ----"
    grep -i -E "error|fatal|exception" /tmp/arm_launch.log | head -40
fi
kill $launch 2>/dev/null || true
exit $status
