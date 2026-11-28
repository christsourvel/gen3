// Does Kinova's prebuilt C++ Kortex library (libKortexApiCpp.a) run on this
// machine, linked by this compiler? No arm needed:
//   1. its protobuf messages: build, serialize and parse a reach-pose action
//   2. its TCP transport and router: connect to an address and report what
//      happens (refused or unreachable is the expected outcome without an arm)
//
//   smoke_test <ip>
#include <BaseClientRpc.h>
#include <RouterClient.h>
#include <SessionManager.h>
#include <TransportClientTcp.h>

#include <cmath>
#include <iostream>
#include <string>

namespace k_api = Kinova::Api;

int main(int argc, char** argv) {
  const std::string ip = argc > 1 ? argv[1] : "127.0.0.1";
  int failures = 0;

  k_api::Base::Action action;
  action.set_name("smoke");
  auto pose = action.mutable_reach_pose()->mutable_target_pose();
  pose->set_x(0.45f);
  pose->set_z(0.25f);
  pose->set_theta_x(180.0f);
  action.mutable_reach_pose()->mutable_constraint()->mutable_speed()->set_translation(0.1f);
  std::string bytes;
  action.SerializeToString(&bytes);
  k_api::Base::Action back;
  bool parsed = back.ParseFromString(bytes);
  bool same = parsed && std::fabs(back.reach_pose().target_pose().x() - 0.45f) < 1e-6 &&
              back.reach_pose().constraint().speed().translation() > 0.09f;
  std::cout << "protobuf round trip: " << (same ? "ok" : "FAIL") << " (" << bytes.size()
            << " bytes)" << std::endl;
  failures += !same;

  auto error_callback = [](k_api::KError err) {
    std::cout << "router error callback: " << err.toString() << std::endl;
  };
  auto transport = new k_api::TransportClientTcp();
  auto router = new k_api::RouterClient(transport, error_callback);
  bool connected = false;
  try {
    connected = transport->connect(ip, 10000);
  } catch (k_api::KDetailedException& ex) {
    std::cout << "connect raised KDetailedException: " << ex.what() << std::endl;
  } catch (std::exception& ex) {
    std::cout << "connect raised: " << ex.what() << std::endl;
  }
  std::cout << "tcp connect to " << ip << ":10000: " << (connected ? "connected" : "not connected")
            << std::endl;
  if (connected) transport->disconnect();
  delete router;
  delete transport;

  std::cout << (failures ? "SMOKE TEST FAILED" : "smoke test passed") << std::endl;
  return failures;
}
