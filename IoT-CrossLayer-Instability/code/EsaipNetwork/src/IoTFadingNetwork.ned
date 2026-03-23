package esaipnetwork;

import inet.networklayer.configurator.ipv4.Ipv4NetworkConfigurator;
import inet.node.inet.WirelessHost;
import inet.physicallayer.wireless.common.medium.RadioMedium;

network IoTFadingNetwork
{
    parameters:
        int numHosts = default(2);
        @display("bgb=650,450;bgi=background/terrain");
    submodules:
        radioMedium: RadioMedium {
            @display("p=325,50");
        }
        configurator: Ipv4NetworkConfigurator {
            @display("p=50,50");
        }
        host[numHosts]: WirelessHost {
            @display("p=150+80*i,250");  // distance réduite
        }
}

