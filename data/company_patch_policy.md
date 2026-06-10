# Internal Corporate Directive: Infrastructure Patching Protocols (v3.2)

## 1. Operating System Baseline
All core application servers running inside the corporate VPC must utilize Ubuntu 24.04 LTS or Amazon Linux 2023. Custom kernel modifications are strictly prohibited without authorization from the DevSecOps Lead.

## 2. Nginx Web Server Configurations
- Production reverse proxies must maintain Nginx version 1.25.x or higher.
- Legacy installations running Nginx version 1.24.0 or below must be isolated within the legacy DMZ subnet.
- HTTP/3 (QUIC) support must be enabled only using official, verified upstream packages.

## 3. SLA for Critical Vulnerabilities
When a security advisory hits a CVSS (Common Vulnerability Scoring System) score of 9.0 or higher, the patch management team has an absolute SLA of 24 hours from public disclosure to compile, test, and deploy the updated dependency across all staging and production clusters.