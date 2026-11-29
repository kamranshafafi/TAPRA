// TAPRA validation in ns-3.38.
//
// Reads the CSV files written by tapra_export.py and measures what the network
// actually delivers to the UAV.
//
// Channel: free-space loss + mean extra loss for LoS or NLoS (Al-Hourani et al.,
// Globecom 2014, urban 5.8 GHz: 1.2 / 23 dB). LoS or NLoS is decided PER LINK by
// ns-3's own BuildingsChannelConditionModel, using the same buildings.
// Wi-Fi: same as wifi_calib_ax.cc: 802.11ax, the UAV is the access point, ground
// nodes are stations with contention access; ch 50 (160 MHz), Yans PHY with the
// Nist error model, IdealWifiManager, 20 dBm, 0 dBi. RTS/CTS is switched on for all
// data frames once the stations have associated.
// Traffic: uplink UDP at each node's demand, 1400-byte packets, random start phase.
// --senders=servable (recommended): only nodes the planner admits in a slot send.
//
// Modes:
//   --mode=snapshot   one short simulation per slot, nodes and UAV fixed at the
//                     slot-start positions (what the planner assumed). Default.
//   --mode=inslot     static snapshots at 25%, 50% and 75% of every slot, with the
//                     UAV on its flight path and the nodes on their 1-second tracks at
//                     that moment; senders = nodes admitted for the slot. Measures the
//                     slot-average service without ns-3.38's mobility/re-association
//                     faults (it does not include the time needed to re-associate).
//   --mode=continuous one simulation over all slots; nodes move every second along
//                     their street tracks and the UAV flies between positions at
//                     v_max, so transit effects are included.
//
// Outputs in --dir:
//   ns3_slot_node_<mode>.csv  slot,node,demand_mbps,delivered_mbps,los_ns3
//   ns3_flow_<mode>.csv       slot,node,tx_pkts,rx_pkts,pdr,mean_delay_ms
//                             (slot = 0 means the whole continuous run)
//
// Build and run (from ns-3-dev):
//   cp tapra_validate.cc scratch/
//   ./ns3 build tapra_validate
//   ./ns3 run "tapra_validate --dir=... --slots=50 --tau=10 --mode=snapshot"

#include "ns3/applications-module.h"
#include "ns3/buildings-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagation-module.h"
#include "ns3/wifi-module.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace ns3
{

// ---------------------------------------------------------------- loss model
class AtgGeometricLossModel : public PropagationLossModel
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::AtgGeometricLossModel")
                                .SetParent<PropagationLossModel>()
                                .SetGroupName("Propagation")
                                .AddConstructor<AtgGeometricLossModel>();
        return tid;
    }

    void Configure(Ptr<ChannelConditionModel> cond, double freqHz, double etaLos, double etaNlos)
    {
        m_cond = cond;
        m_freq = freqHz;
        m_etaLos = etaLos;
        m_etaNlos = etaNlos;
    }

    bool IsLos(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b) const
    {
        Ptr<ChannelCondition> c = m_cond->GetChannelCondition(a, b);
        return c->GetLosCondition() == ChannelCondition::LOS;
    }

    double GetLoss(Ptr<MobilityModel> a, Ptr<MobilityModel> b) const
    {
        double d = std::max(1.0, a->GetDistanceFrom(b));
        double fspl = 20.0 * std::log10(4.0 * M_PI * d * m_freq / 299792458.0);
        return fspl + (IsLos(a, b) ? m_etaLos : m_etaNlos);
    }

  private:
    double DoCalcRxPower(double txPowerDbm,
                         Ptr<MobilityModel> a,
                         Ptr<MobilityModel> b) const override
    {
        return txPowerDbm - GetLoss(a, b);
    }

    int64_t DoAssignStreams(int64_t) override
    {
        return 0;
    }

    Ptr<ChannelConditionModel> m_cond;
    double m_freq{5250e6};
    double m_etaLos{1.2};
    double m_etaNlos{23.0};
};

NS_OBJECT_ENSURE_REGISTERED(AtgGeometricLossModel);

} // namespace ns3

using namespace ns3;

// ---------------------------------------------------------------- CSV input
static std::vector<std::vector<double>>
ReadCsv(const std::string& path)
{
    std::ifstream in(path);
    NS_ABORT_MSG_IF(!in.is_open(), "Cannot open " << path);
    std::vector<std::vector<double>> rows;
    std::string line;
    std::getline(in, line); // header
    while (std::getline(in, line))
    {
        if (line.empty())
        {
            continue;
        }
        std::vector<double> r;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ','))
        {
            r.push_back(std::stod(cell));
        }
        rows.push_back(r);
    }
    return rows;
}

// ---------------------------------------------------------------- run state
struct RunState
{
    std::map<uint32_t, uint32_t> ipToNode; // IPv4 as uint32 -> node id
    std::vector<std::vector<double>> rxBytes; // [slot][node index]
    double tStart{0.0};
    double binLen{1.0};
    int slotOffset{0};
};

static RunState g_state;
static bool g_rtsCts = true;

static void
RxTrace(Ptr<const Packet> p, const Address& from)
{
    if (!InetSocketAddress::IsMatchingType(from))
    {
        return;
    }
    uint32_t ip = InetSocketAddress::ConvertFrom(from).GetIpv4().Get();
    auto it = g_state.ipToNode.find(ip);
    if (it == g_state.ipToNode.end())
    {
        return;
    }
    double t = Simulator::Now().GetSeconds() - g_state.tStart;
    if (t < 0)
    {
        return;
    }
    int bin = static_cast<int>(std::floor(t / g_state.binLen));
    if (bin >= 0 && bin < static_cast<int>(g_state.rxBytes.size()))
    {
        g_state.rxBytes[bin][it->second] += p->GetSize();
    }
}

struct Inputs
{
    std::vector<std::vector<double>> buildings, demands, nodesSlot, nodesTrack, uavSlot, uavTrack;
    std::vector<std::vector<double>> planner; // slot,node,demand,pred_served,pred_los
    bool servableOnly{false};
    uint32_t nNodes{0};
};

struct Positions
{
    Vector uav;
    std::vector<Vector> nodes;
};

// linear interpolation in a track given as rows (t, x, y, z) starting at column c0
static Vector
InterpTrack(const std::vector<std::vector<double>>& rows, size_t c0, double t)
{
    if (t <= rows.front()[c0])
    {
        const auto& r = rows.front();
        return Vector(r[c0 + 1], r[c0 + 2], r[c0 + 3]);
    }
    for (size_t i = 1; i < rows.size(); ++i)
    {
        if (rows[i][c0] >= t)
        {
            const auto& a = rows[i - 1];
            const auto& b = rows[i];
            double w = (b[c0] > a[c0]) ? (t - a[c0]) / (b[c0] - a[c0]) : 1.0;
            return Vector(a[c0 + 1] + w * (b[c0 + 1] - a[c0 + 1]),
                          a[c0 + 2] + w * (b[c0 + 2] - a[c0 + 2]),
                          a[c0 + 3] + w * (b[c0 + 3] - a[c0 + 3]));
        }
    }
    const auto& r = rows.back();
    return Vector(r[c0 + 1], r[c0 + 2], r[c0 + 3]);
}

// One simulation. Snapshot: slotFrom == slotTo, static positions.
// Continuous: all slots, waypoint mobility.
static void
RunOnce(const Inputs& in,
        bool continuous,
        int slot,
        uint32_t nSlots,
        double tau,
        double warmup,
        double measure,
        double etaLos,
        double etaNlos,
        uint32_t run,
        std::ofstream& outNode,
        std::ofstream& outFlow,
        const Positions* pos = nullptr)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(run);
    const uint32_t N = in.nNodes;
    // stations need time to associate (longer with many stations); traffic starts after
    const double assocTime = 1.0 + 0.25 * N;
    warmup = std::max(warmup, assocTime + 1.0);

    for (const auto& b : in.buildings)
    {
        Ptr<Building> bld = CreateObject<Building>();
        bld->SetBoundaries(Box(b[0], b[1], b[2], b[3], 0.0, b[4]));
    }

    NodeContainer uav;
    uav.Create(1);
    NodeContainer gnd;
    gnd.Create(N);
    NodeContainer all(uav, gnd);

    // mobility
    MobilityHelper mh;
    if (!continuous)
    {
        mh.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        mh.Install(all);
        if (pos)
        {
            uav.Get(0)->GetObject<MobilityModel>()->SetPosition(pos->uav);
            for (uint32_t i = 0; i < N; ++i)
            {
                gnd.Get(i)->GetObject<MobilityModel>()->SetPosition(pos->nodes[i]);
            }
        }
        for (const auto& r : in.uavSlot)
        {
            if (pos)
            {
                break;
            }
            if (static_cast<int>(r[0]) == slot)
            {
                uav.Get(0)->GetObject<MobilityModel>()->SetPosition(Vector(r[1], r[2], r[3]));
            }
        }
        for (const auto& r : in.nodesSlot)
        {
            if (pos)
            {
                break;
            }
            if (static_cast<int>(r[0]) == slot)
            {
                gnd.Get(static_cast<uint32_t>(r[1]) - 1)
                    ->GetObject<MobilityModel>()
                    ->SetPosition(Vector(r[2], r[3], r[4]));
            }
        }
    }
    else
    {
        mh.SetMobilityModel("ns3::WaypointMobilityModel");
        mh.Install(all);
        auto addWp = [&](Ptr<Node> n, double t, double x, double y, double z) {
            n->GetObject<WaypointMobilityModel>()->AddWaypoint(
                Waypoint(Seconds(t), Vector(x, y, z)));
        };
        const auto& u0 = in.uavTrack.front();
        addWp(uav.Get(0), 0.0, u0[1], u0[2], u0[3]);
        for (const auto& r : in.uavTrack)
        {
            addWp(uav.Get(0), warmup + r[0] + 1e-6, r[1], r[2], r[3]);
        }
        std::vector<bool> first(N, true);
        for (const auto& r : in.nodesTrack)
        {
            uint32_t i = static_cast<uint32_t>(r[0]) - 1;
            if (first[i])
            {
                addWp(gnd.Get(i), 0.0, r[2], r[3], r[4]);
                first[i] = false;
            }
            addWp(gnd.Get(i), warmup + r[1] + 1e-6, r[2], r[3], r[4]);
        }
    }
    BuildingsHelper::Install(all);

    // channel
    Ptr<BuildingsChannelConditionModel> cond = CreateObject<BuildingsChannelConditionModel>();
    Ptr<AtgGeometricLossModel> loss = CreateObject<AtgGeometricLossModel>();
    loss->Configure(cond, 5250e6, etaLos, etaNlos);
    Ptr<YansWifiChannel> channel = CreateObject<YansWifiChannel>();
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    channel->SetPropagationLossModel(loss);

    YansWifiPhyHelper phy;
    phy.SetChannel(channel);
    phy.SetErrorRateModel("ns3::NistErrorRateModel");
    phy.Set("ChannelSettings", StringValue("{50, 160, BAND_5GHZ, 0}"));
    phy.Set("TxPowerStart", DoubleValue(20.0));
    phy.Set("TxPowerEnd", DoubleValue(20.0));
    phy.Set("TxGain", DoubleValue(0.0));
    phy.Set("RxGain", DoubleValue(0.0));
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211ax);
    wifi.SetRemoteStationManager("ns3::IdealWifiManager");
    Ssid ssid("tapra");
    WifiMacHelper mac;
    mac.SetType("ns3::StaWifiMac", "Ssid", SsidValue(ssid));
    NetDeviceContainer staDev = wifi.Install(phy, mac, gnd);
    mac.SetType("ns3::ApWifiMac", "Ssid", SsidValue(ssid));
    NetDeviceContainer apDev = wifi.Install(phy, mac, uav);

    InternetStackHelper internet;
    internet.Install(all);
    Ipv4AddressHelper ipv4;
    ipv4.SetBase("10.0.0.0", "255.255.0.0");
    Ipv4InterfaceContainer apIf = ipv4.Assign(apDev);
    Ipv4InterfaceContainer staIf = ipv4.Assign(staDev);

    // RTS/CTS on every data frame, switched on after association
    if (g_rtsCts)
    {
        Simulator::Schedule(Seconds(assocTime), []() {
            bool ok = Config::SetFailSafe("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/"
                                          "RemoteStationManager/RtsCtsThreshold",
                                          UintegerValue(0));
            if (!ok)
            {
                std::cerr << "WARNING: could not switch on RTS/CTS" << std::endl;
            }
        });
    }
    Simulator::Schedule(Seconds(assocTime + 0.4), [staDev, slot]() {
        uint32_t a = 0;
        for (uint32_t i = 0; i < staDev.GetN(); ++i)
        {
            auto m = DynamicCast<StaWifiMac>(DynamicCast<WifiNetDevice>(staDev.Get(i))->GetMac());
            a += (m && m->IsAssociated()) ? 1 : 0;
        }
        std::cerr << "slot " << slot << ": associated " << a << "/" << staDev.GetN() << std::endl;
    });

    // traffic: every ground node sends its demand to the UAV
    double tEnd = continuous ? warmup + nSlots * tau : warmup + measure;
    PacketSinkHelper sinkH("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), 9));
    // (the UAV is node 0 of `all`; access point address apIf.GetAddress(0))
    ApplicationContainer sinkApp = sinkH.Install(uav.Get(0));
    sinkApp.Start(Seconds(0.0));
    Ptr<PacketSink> sink = DynamicCast<PacketSink>(sinkApp.Get(0));

    g_state = RunState();
    auto servable = [&](int k, uint32_t id) {
        if (!in.servableOnly)
        {
            return true;
        }
        for (const auto& r : in.planner)
        {
            if (static_cast<int>(r[0]) == k && static_cast<uint32_t>(r[1]) == id)
            {
                return r[3] > 0.0;
            }
        }
        return false;
    };
    for (const auto& d : in.demands)
    {
        uint32_t id = static_cast<uint32_t>(d[0]);
        uint32_t i = id - 1;
        g_state.ipToNode[staIf.GetAddress(i).Get()] = i;
        std::ostringstream rate;
        rate << d[1] << "Mbps";
        OnOffHelper onoff("ns3::UdpSocketFactory", InetSocketAddress(apIf.GetAddress(0), 9));
        onoff.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1.0]"));
        onoff.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0.0]"));
        onoff.SetAttribute("PacketSize", UintegerValue(1400));
        onoff.SetAttribute("DataRate", StringValue(rate.str()));
        if (!continuous)
        {
            if (!servable(slot, id))
            {
                continue; // not admitted in this slot: stays silent
            }
            ApplicationContainer app = onoff.Install(gnd.Get(i));
            Ptr<UniformRandomVariable> u = CreateObject<UniformRandomVariable>();
            app.Start(Seconds(assocTime + 0.5 + u->GetValue(0.0, 0.05))); // after association, random phase
            app.Stop(Seconds(tEnd));
        }
        else
        {
            for (uint32_t k = 1; k <= nSlots; ++k)
            {
                if (!servable(static_cast<int>(k), id))
                {
                    continue;
                }
                Ptr<UniformRandomVariable> u = CreateObject<UniformRandomVariable>();
                double t0 = ((k == 1) ? assocTime + 0.5 : warmup + (k - 1) * tau) + u->GetValue(0.0, 0.05);
                ApplicationContainer app = onoff.Install(gnd.Get(i));
                app.Start(Seconds(t0));
                app.Stop(Seconds(warmup + k * tau));
            }
        }
    }
    g_state.tStart = warmup;
    g_state.binLen = continuous ? tau : measure;
    g_state.rxBytes.assign(continuous ? nSlots : 1, std::vector<double>(N, 0.0));
    sink->TraceConnectWithoutContext("Rx", MakeCallback(&RxTrace));

    // LoS flags as ns-3 sees them: snapshot = at the planned positions;
    // continuous = mid-slot, after the UAV has (normally) reached its new position
    std::vector<std::vector<int>> los(continuous ? nSlots : 1, std::vector<int>(N, 0));
    auto recordLos = [&](uint32_t bin) {
        Ptr<MobilityModel> mu = uav.Get(0)->GetObject<MobilityModel>();
        for (uint32_t i = 0; i < N; ++i)
        {
            los[bin][i] = loss->IsLos(mu, gnd.Get(i)->GetObject<MobilityModel>()) ? 1 : 0;
        }
    };
    if (continuous)
    {
        for (uint32_t k = 0; k < nSlots; ++k)
        {
            Simulator::Schedule(Seconds(warmup + (k + 0.5) * tau), [&recordLos, k]() { recordLos(k); });
        }
    }
    else
    {
        Simulator::Schedule(Seconds(warmup), [&recordLos]() { recordLos(0); });
    }

    FlowMonitorHelper fmh;
    Ptr<FlowMonitor> mon = fmh.InstallAll();

    Simulator::Stop(Seconds(tEnd + 0.05));
    Simulator::Run();

    for (size_t bin = 0; bin < g_state.rxBytes.size(); ++bin)
    {
        int slotId = continuous ? static_cast<int>(bin) + 1 : slot;
        for (uint32_t i = 0; i < N; ++i)
        {
            double mbps = g_state.rxBytes[bin][i] * 8.0 / g_state.binLen / 1e6;
            outNode << slotId << "," << i + 1 << "," << in.demands[i][1] << "," << mbps << ","
                    << los[bin][i] << "\n";
        }
    }
    mon->CheckForLostPackets();
    Ptr<Ipv4FlowClassifier> cls = DynamicCast<Ipv4FlowClassifier>(fmh.GetClassifier());
    for (const auto& kv : mon->GetFlowStats())
    {
        Ipv4FlowClassifier::FiveTuple t = cls->FindFlow(kv.first);
        auto it = g_state.ipToNode.find(t.sourceAddress.Get());
        if (it == g_state.ipToNode.end() || t.destinationPort != 9)
        {
            continue;
        }
        const auto& s = kv.second;
        double pdr = s.txPackets ? double(s.rxPackets) / s.txPackets : 0.0;
        double delay = s.rxPackets ? s.delaySum.GetSeconds() / s.rxPackets * 1e3 : -1.0;
        outFlow << (continuous ? 0 : slot) << "," << it->second + 1 << "," << s.txPackets << ","
                << s.rxPackets << "," << pdr << "," << delay << "\n";
    }
    outNode.flush();
    outFlow.flush();
    Simulator::Destroy();
}

int
main(int argc, char* argv[])
{
    std::string dir = ".";
    std::string mode = "snapshot";
    uint32_t nSlots = 50;
    double tau = 10.0;
    double warmup = 0.5;
    double measure = 2.0;
    double etaLos = 1.2;
    double etaNlos = 23.0;
    uint32_t run = 1;
    uint32_t firstSlot = 1;
    std::string senders = "servable";
    double queueMaxDelay = 0.0;
    uint32_t maxMissedBeacons = 0;
    bool rtsCts = true;
    CommandLine cmd(__FILE__);
    cmd.AddValue("senders", "all = every node sends; servable = only nodes the planner serves", senders);
    cmd.AddValue("rtsCts", "Use RTS/CTS for every data frame", rtsCts);
    cmd.AddValue("queueMaxDelay",
                 "Wi-Fi queue lifetime in s (0 = ns-3 default 0.5 s)", queueMaxDelay);
    cmd.AddValue("maxMissedBeacons",
                 "Beacons a station may miss before it disassociates (0 = ns-3 default 10)",
                 maxMissedBeacons);
    cmd.AddValue("dir", "Folder written by tapra_export.py", dir);
    cmd.AddValue("mode", "snapshot or continuous", mode);
    cmd.AddValue("slots", "Number of slots", nSlots);
    cmd.AddValue("tau", "Slot length (s)", tau);
    cmd.AddValue("warmup", "Warm-up before measuring (s)", warmup);
    cmd.AddValue("measure", "Measurement window per slot in snapshot mode (s)", measure);
    cmd.AddValue("etaLos", "Extra loss for LoS links (dB)", etaLos);
    cmd.AddValue("etaNlos", "Extra loss for NLoS links (dB)", etaNlos);
    cmd.AddValue("run", "RNG run number", run);
    cmd.AddValue("firstSlot",
                 "First slot to simulate; > 1 resumes an interrupted run and appends to its CSV files",
                 firstSlot);
    cmd.Parse(argc, argv);

    Inputs in;
    in.buildings = ReadCsv(dir + "/buildings.csv");
    in.demands = ReadCsv(dir + "/demands.csv");
    in.nodesSlot = ReadCsv(dir + "/nodes_slot.csv");
    in.uavSlot = ReadCsv(dir + "/uav_slot.csv");
    in.nNodes = in.demands.size();
    bool continuous = (mode == "continuous");
    bool inslot = (mode == "inslot");
    in.servableOnly = (senders == "servable");
    in.planner = ReadCsv(dir + "/planner_slot_node.csv");
    g_rtsCts = rtsCts;
    if (maxMissedBeacons > 0)
    {
        // ns-3.38 aborts in StaWifiMac ("No BSSID set for the link on which the
        // (Re)Association Request is to be sent") when a moving station loses the beacons,
        // disassociates and tries to re-associate. The UAV is the only access point, so a
        // station keeps its association across NLoS periods and simply cannot receive or
        // send while the link is too weak (association state is kept across slots).
        Config::SetDefault("ns3::StaWifiMac::MaxMissedBeacons", UintegerValue(maxMissedBeacons));
    }
    if (queueMaxDelay > 0)
    {
        // With moving nodes, ns-3.38 hit an internal assertion (WifiMacQueue,
        // "mpdu && mpdu->IsQueued()"), most likely when a packet already handed to the
        // MAC expires from the queue. A longer lifetime avoids those expiries.
        Config::SetDefault("ns3::WifiMacQueue::MaxDelay", TimeValue(Seconds(queueMaxDelay)));
    }
    std::string tag = mode + "_" + senders + (rtsCts ? "_rts" : "");
    if (continuous || inslot)
    {
        in.nodesTrack = ReadCsv(dir + "/nodes_track.csv");
        in.uavTrack = ReadCsv(dir + "/uav_track.csv");
    }

    // ns-3.38 sometimes aborts inside the Wi-Fi module (PhyEntity reception assertion,
    // association retry without BSSID). A run can then be resumed with --firstSlot,
    // a different --run, and the CSV files are appended to instead of overwritten.
    const auto openMode = (firstSlot > 1) ? std::ios::app : std::ios::out;
    std::ofstream outNode(dir + "/ns3_slot_node_" + tag + ".csv", openMode);
    std::ofstream outFlow(dir + "/ns3_flow_" + tag + ".csv", openMode);
    if (firstSlot <= 1)
    {
        outNode << "slot,node,demand_mbps,delivered_mbps,los_ns3\n";
        outFlow << "slot,node,tx_pkts,rx_pkts,pdr,mean_delay_ms\n";
    }

    if (continuous)
    {
        RunOnce(in, true, 0, nSlots, tau, warmup, measure, etaLos, etaNlos, run,
                outNode, outFlow);
    }
    else if (inslot)
    {
        // per-node tracks
        std::vector<std::vector<std::vector<double>>> tr(in.nNodes);
        for (const auto& r : in.nodesTrack)
        {
            tr[static_cast<uint32_t>(r[0]) - 1].push_back(r);
        }
        for (uint32_t k = std::max(1u, firstSlot); k <= nSlots; ++k)
        {
            for (double f : {0.25, 0.5, 0.75})
            {
                double t = (k - 1) * tau + f * tau;
                Positions p;
                p.uav = InterpTrack(in.uavTrack, 0, t);
                for (uint32_t i = 0; i < in.nNodes; ++i)
                {
                    p.nodes.push_back(InterpTrack(tr[i], 1, t));
                }
                RunOnce(in, false, k, nSlots, tau, warmup, measure, etaLos, etaNlos, run,
                        outNode, outFlow, &p);
            }
            outNode.flush(); // an abort later must not lose the rows of finished slots
            outFlow.flush();
            std::cerr << "slot " << k << "/" << nSlots << " done" << std::endl;
        }
    }
    else
    {
        for (uint32_t k = std::max(1u, firstSlot); k <= nSlots; ++k)
        {
            RunOnce(in, false, k, nSlots, tau, warmup, measure, etaLos, etaNlos, run, outNode,
                    outFlow);
            outNode.flush(); // an abort later must not lose the rows of finished slots
            outFlow.flush();
            std::cerr << "slot " << k << "/" << nSlots << " done" << std::endl;
        }
    }
    return 0;
}
