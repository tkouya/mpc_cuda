# Root-finding results: results/gb10

## Convergence / accuracy (run to max|correction| < 2^-floor(0.75p))

`it` = iterations (cpu/mpc/fc, `*` = limit reached, `+` = stopped by the stagnation rule, not converged); `fwd` = forward error vs reference roots of the rounded-coefficient polynomial; `nres` = normalized residual; `maxres` = max|p(x_i)| (cu_fcomplex).

| problem | method | n | bits | log2(n!) | coeff inexact | it cpu/mpc/fc | fwd cpu | fwd mpc | fwd fc | nres cpu | nres mpc | nres fc | maxres fc | ref bits | ref ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wilkinson | aberth | 32 | 256 | 118 | 0 | 166+/113+/113+ | 2.1e-54 | 1.9e-54 | 1.9e-54 | 1.9e-78 | 3.6e-78 | 3.6e-78 | 5.2e-25 | 64 | 1 |
| wilkinson | aberth | 32 | 512 | 118 | 0 | 14/14/14 | 1.1e-131 | 4.3e-131 | 4.3e-131 | 1.8e-155 | 3.6e-155 | 3.6e-155 | 2.0e-102 | 64 | 1 |
| wilkinson | aberth | 32 | 1024 | 118 | 0 | 14/14/14 | 8.3e-286 | 1.7e-285 | 1.7e-285 | 1.3e-309 | 2.0e-309 | 2.0e-309 | 1.8e-256 | 64 | 1 |
| wilkinson | aberth | 64 | 256 | 296 | 11 | 144+/134+/134+ | 3.0e-30 | 8.1e-30 | 8.1e-30 | 1.5e-78 | 4.5e-78 | 4.5e-78 | 4.0e+48 | 2048 | 1 |
| wilkinson | aberth | 64 | 512 | 296 | 0 | 123+/126+/126+ | 4.1e-107 | 9.9e-107 | 9.9e-107 | 1.6e-155 | 3.6e-155 | 3.6e-155 | 3.6e-29 | 64 | 1 |
| wilkinson | aberth | 64 | 1024 | 296 | 0 | 24/24/24 | 2.7e-261 | 7.8e-261 | 7.8e-261 | 9.5e-310 | 4.2e-309 | 4.2e-309 | 1.4e-183 | 64 | 1 |
| wilkinson | aberth | 96 | 256 | 498 | 65 | 156+/349+/349+ | 9.6e-6 | 2.0e-5 | 2.0e-5 | 1.8e-78 | 3.9e-78 | 3.9e-78 | 1.6e+128 | 2048 | 1 |
| wilkinson | aberth | 96 | 512 | 498 | 0 | 144+/136+/136+ | 5.5e-83 | 1.7e-82 | 1.7e-82 | 1.1e-155 | 2.5e-155 | 2.5e-155 | 3.6e+51 | 64 | 1 |
| wilkinson | aberth | 96 | 1024 | 498 | 0 | 36/36/36 | 6.5e-237 | 2.8e-236 | 2.8e-236 | 1.2e-309 | 2.5e-309 | 2.5e-309 | 6.4e-104 | 64 | 1 |
| wilkinson | aberth | 128 | 256 | 716 | 101 | 208+/257+/257+ | 1.1e+1 | 9.5e+0 | 9.5e+0 | 3.4e-75 | 3.1e-78 | 3.1e-78 | 7.0e+213 | 2048 | 1 |
| wilkinson | aberth | 128 | 512 | 716 | 61 | 149+/155+/155+ | 1.9e-58 | 4.0e-58 | 4.0e-58 | 1.1e-155 | 2.5e-155 | 2.5e-155 | 2.6e+136 | 2048 | 1 |
| wilkinson | aberth | 128 | 1024 | 716 | 0 | 148+/148+/148+ | 1.1e-212 | 2.9e-212 | 2.9e-212 | 1.1e-309 | 2.0e-309 | 2.0e-309 | 3.6e-18 | 64 | 1 |
| wilkinson | aberth | 160 | 256 | 946 | 135 | 129+/117+/117+ | 1.6e+1 | 2.1e+1 | 2.1e+1 | 5.5e-76 | 9.5e-71 | 9.5e-71 | 1.6e+310 | 2048 | 1 |
| wilkinson | aberth | 160 | 512 | 946 | 101 | 196+/413+/413+ | 8.9e-34 | 1.7e-33 | 1.7e-33 | 1.0e-155 | 3.1e-155 | 3.1e-155 | 6.1e+224 | 2048 | 1 |
| wilkinson | aberth | 160 | 1024 | 946 | 0 | 155+/155+/155+ | 5.2e-188 | 9.5e-188 | 9.5e-188 | 8.3e-310 | 2.0e-309 | 2.0e-309 | 5.0e+70 | 64 | 1 |
| wilkinson | aberth | 192 | 256 | 1184 | 169 | 101+/102+/102+ | 4.1e+1 | 4.6e+1 | 4.6e+1 | 3.9e-77 | 2.3e-74 | 2.3e-74 | 6.2e+404 | 2048 | 1 |
| wilkinson | aberth | 192 | 512 | 1184 | 137 | 177+/188+/188+ | 2.5e-9 | 5.9e-9 | 5.9e-9 | 1.4e-155 | 2.2e-155 | 2.2e-155 | 4.0e+315 | 2048 | 1 |
| wilkinson | aberth | 192 | 1024 | 1184 | 40 | 236+/166+/166+ | 1.7e-163 | 3.1e-163 | 3.1e-163 | 7.0e-310 | 1.9e-309 | 1.9e-309 | 1.6e+161 | 4096 | 1 |
| wilkinson | sts | 32 | 256 | 118 | 0 | 134+/117+/134+ | 3.6e-55 | 2.4e-54 | 3.6e-55 | 2.4e-78 | 2.8e-78 | 2.4e-78 | 3.5e-25 | 64 | 1 |
| wilkinson | sts | 32 | 512 | 118 | 0 | 16/16/16 | 8.4e-132 | 4.3e-131 | 8.4e-132 | 1.3e-155 | 3.6e-155 | 1.3e-155 | 1.6e-102 | 64 | 1 |
| wilkinson | sts | 32 | 1024 | 118 | 0 | 17/17/17 | 5.5e-286 | 1.9e-285 | 5.5e-286 | 1.2e-309 | 3.1e-309 | 1.2e-309 | 1.9e-256 | 64 | 1 |
| wilkinson | sts | 64 | 256 | 296 | 11 | 205+/130+/205+ | 3.2e-30 | 1.2e-29 | 3.2e-30 | 1.9e-78 | 3.3e-78 | 1.9e-78 | 9.2e+47 | 2048 | 1 |
| wilkinson | sts | 64 | 512 | 296 | 0 | 127+/127+/127+ | 2.2e-107 | 7.1e-107 | 2.2e-107 | 1.3e-155 | 4.0e-155 | 1.3e-155 | 2.6e-29 | 64 | 1 |
| wilkinson | sts | 64 | 1024 | 296 | 0 | 27/27/27 | 1.7e-261 | 4.1e-261 | 1.7e-261 | 1.0e-309 | 1.9e-309 | 1.0e-309 | 1.4e-183 | 64 | 1 |
| wilkinson | sts | 96 | 256 | 498 | 65 | 199+/400*/199+ | 1.2e-5 | 1.6e-5 | 1.2e-5 | 1.1e-78 | 2.8e-78 | 1.1e-78 | 1.7e+128 | 2048 | 1 |
| wilkinson | sts | 96 | 512 | 498 | 0 | 140+/140+/140+ | 5.9e-83 | 3.8e-82 | 5.9e-83 | 1.1e-155 | 3.2e-155 | 1.1e-155 | 1.2e+51 | 64 | 1 |
| wilkinson | sts | 96 | 1024 | 498 | 0 | 41/41/41 | 8.4e-237 | 1.9e-236 | 8.4e-237 | 1.0e-309 | 2.2e-309 | 1.0e-309 | 1.8e-103 | 64 | 1 |
| wilkinson | sts | 128 | 256 | 716 | 101 | 101+/400*/101+ | 3.0e+0 | 7.2e+0 | 3.0e+0 | 1.8e-78 | 2.7e-78 | 1.8e-78 | 1.7e+213 | 2048 | 1 |
| wilkinson | sts | 128 | 512 | 716 | 61 | 248+/157+/248+ | 2.9e-58 | 4.9e-58 | 2.9e-58 | 1.5e-155 | 3.0e-155 | 1.5e-155 | 3.5e+135 | 2048 | 1 |
| wilkinson | sts | 128 | 1024 | 716 | 0 | 151+/151+/151+ | 2.5e-212 | 4.3e-212 | 2.5e-212 | 9.3e-310 | 2.0e-309 | 9.3e-310 | 4.5e-19 | 64 | 1 |
| wilkinson | sts | 160 | 256 | 946 | 135 | 143+/106+/143+ | 3.7e+0 | 2.3e+1 | 3.7e+0 | 1.0e-78 | 8.0e-76 | 1.0e-78 | 4.3e+305 | 2048 | 1 |
| wilkinson | sts | 160 | 512 | 946 | 101 | 167+/327+/167+ | 5.4e-34 | 1.3e-33 | 5.4e-34 | 1.5e-155 | 3.0e-155 | 1.5e-155 | 1.5e+224 | 2048 | 1 |
| wilkinson | sts | 160 | 1024 | 946 | 0 | 265+/169+/265+ | 4.3e-188 | 1.1e-187 | 4.3e-188 | 7.6e-310 | 2.1e-309 | 7.6e-310 | 1.4e+70 | 64 | 1 |
| wilkinson | sts | 192 | 256 | 1184 | 169 | 144+/103+/144+ | 1.6e+0 | 4.6e+1 | 1.6e+0 | 1.3e-78 | 9.8e-33 | 1.3e-78 | 4.2e+404 | 2048 | 1 |
| wilkinson | sts | 192 | 512 | 1184 | 137 | 206+/204+/206+ | 2.2e-9 | 5.4e-9 | 2.2e-9 | 1.0e-155 | 3.6e-155 | 1.0e-155 | 1.4e+315 | 2048 | 1 |
| wilkinson | sts | 192 | 1024 | 1184 | 40 | 181+/181+/181+ | 1.4e-163 | 4.1e-163 | 1.4e-163 | 9.1e-310 | 2.6e-309 | 9.1e-310 | 1.4e+161 | 4096 | 1 |
| chebyshev | aberth | 32 | 256 | 118 | 16 | 9/9/9 | 3.8e-73 | 5.5e-73 | 5.5e-73 | 1.9e-77 | 1.9e-77 | 1.9e-77 | 1.5e-76 | 2048 | 1 |
| chebyshev | aberth | 32 | 512 | 118 | 16 | 9/9/9 | 1.8e-150 | 6.9e-150 | 6.9e-150 | 1.9e-154 | 1.9e-154 | 1.9e-154 | 1.4e-153 | 2048 | 1 |
| chebyshev | aberth | 32 | 1024 | 118 | 16 | 10/10/10 | 8.1e-305 | 4.1e-304 | 4.1e-304 | 2.3e-308 | 2.3e-308 | 2.3e-308 | 2.1e-307 | 4096 | 1 |
| chebyshev | aberth | 64 | 256 | 296 | 32 | 15/15/15 | 2.0e-67 | 1.7e-67 | 1.7e-67 | 3.3e-77 | 7.8e-77 | 7.8e-77 | 6.8e-75 | 2048 | 1 |
| chebyshev | aberth | 64 | 512 | 296 | 32 | 15/15/15 | 6.5e-145 | 2.7e-144 | 2.7e-144 | 2.2e-154 | 1.8e-154 | 1.8e-154 | 3.3e-152 | 2048 | 1 |
| chebyshev | aberth | 64 | 1024 | 296 | 32 | 15/15/15 | 1.0e-298 | 1.6e-298 | 1.6e-298 | 2.0e-308 | 2.3e-308 | 2.3e-308 | 4.8e-306 | 4096 | 1 |
| chebyshev | aberth | 96 | 256 | 498 | 47 | 19/19/19 | 9.0e-62 | 3.2e-61 | 3.2e-61 | 7.1e-77 | 7.1e-77 | 7.1e-77 | 1.8e-73 | 2048 | 1 |
| chebyshev | aberth | 96 | 512 | 498 | 47 | 19/19/19 | 1.1e-138 | 2.2e-138 | 2.2e-138 | 6.5e-154 | 9.3e-154 | 9.3e-154 | 3.4e-150 | 2048 | 1 |
| chebyshev | aberth | 96 | 1024 | 498 | 47 | 20/20/20 | 7.7e-293 | 3.1e-292 | 3.1e-292 | 2.2e-308 | 2.3e-308 | 2.3e-308 | 2.5e-304 | 4096 | 1 |
| chebyshev | aberth | 128 | 256 | 716 | 64 | 125+/125+/125+ | 1.3e-55 | 1.5e-55 | 1.5e-55 | 1.1e-76 | 1.2e-76 | 1.2e-76 | 5.6e-72 | 2048 | 1 |
| chebyshev | aberth | 128 | 512 | 716 | 64 | 25/25/25 | 1.9e-132 | 2.3e-132 | 2.3e-132 | 8.2e-154 | 8.8e-154 | 8.8e-154 | 9.6e-149 | 2048 | 1 |
| chebyshev | aberth | 128 | 1024 | 716 | 64 | 25/25/25 | 8.9e-287 | 1.4e-286 | 1.4e-286 | 5.9e-308 | 6.0e-308 | 6.0e-308 | 1.6e-302 | 4096 | 1 |
| chebyshev | aberth | 160 | 256 | 946 | 80 | 151+/129+/129+ | 1.1e-49 | 2.6e-49 | 2.6e-49 | 3.7e-77 | 3.7e-77 | 3.7e-77 | 3.0e-69 | 2048 | 1 |
| chebyshev | aberth | 160 | 512 | 946 | 80 | 30/30/30 | 1.1e-126 | 2.6e-126 | 2.6e-126 | 9.6e-154 | 1.5e-153 | 1.5e-153 | 1.5e-146 | 2048 | 1 |
| chebyshev | aberth | 160 | 1024 | 946 | 80 | 30/30/30 | 1.0e-280 | 2.8e-280 | 2.8e-280 | 9.4e-308 | 9.8e-308 | 9.8e-308 | 1.3e-300 | 4096 | 1 |
| chebyshev | aberth | 192 | 256 | 1184 | 95 | 229+/135+/135+ | 1.4e-43 | 2.4e-43 | 2.4e-43 | 1.2e-76 | 1.3e-76 | 1.3e-76 | 5.5e-68 | 2048 | 1 |
| chebyshev | aberth | 192 | 512 | 1184 | 95 | 35/35/35 | 1.9e-120 | 4.0e-120 | 4.0e-120 | 1.0e-153 | 2.1e-153 | 2.1e-153 | 5.8e-145 | 2048 | 1 |
| chebyshev | aberth | 192 | 1024 | 1184 | 95 | 35/35/35 | 1.1e-274 | 1.4e-274 | 1.4e-274 | 9.4e-308 | 1.4e-307 | 1.4e-307 | 1.4e-298 | 4096 | 1 |
| chebyshev | sts | 32 | 256 | 118 | 16 | 10/10/10 | 4.4e-73 | 7.6e-73 | 4.4e-73 | 1.8e-77 | 1.8e-77 | 1.8e-77 | 1.2e-76 | 2048 | 1 |
| chebyshev | sts | 32 | 512 | 118 | 16 | 11/11/11 | 2.1e-150 | 4.0e-150 | 2.1e-150 | 2.0e-154 | 1.9e-154 | 2.0e-154 | 2.5e-154 | 2048 | 1 |
| chebyshev | sts | 32 | 1024 | 118 | 16 | 11/11/11 | 2.1e-304 | 4.1e-304 | 2.1e-304 | 2.3e-308 | 2.3e-308 | 2.3e-308 | 5.5e-308 | 4096 | 1 |
| chebyshev | sts | 64 | 256 | 296 | 32 | 16/16/16 | 1.9e-67 | 6.5e-67 | 1.9e-67 | 3.3e-77 | 7.8e-77 | 3.3e-77 | 1.5e-75 | 2048 | 1 |
| chebyshev | sts | 64 | 512 | 296 | 32 | 17/17/17 | 1.8e-144 | 2.5e-144 | 1.8e-144 | 1.8e-154 | 1.8e-154 | 1.8e-154 | 3.0e-152 | 2048 | 1 |
| chebyshev | sts | 64 | 1024 | 296 | 32 | 17/17/17 | 7.1e-299 | 2.0e-298 | 7.1e-299 | 2.0e-308 | 2.3e-308 | 2.0e-308 | 4.9e-307 | 4096 | 1 |
| chebyshev | sts | 96 | 256 | 498 | 47 | 22/22/22 | 9.7e-62 | 1.9e-61 | 9.7e-62 | 7.1e-77 | 7.1e-77 | 7.1e-77 | 9.1e-74 | 2048 | 1 |
| chebyshev | sts | 96 | 512 | 498 | 47 | 22/22/22 | 1.0e-138 | 2.2e-138 | 1.0e-138 | 6.5e-154 | 6.5e-154 | 6.5e-154 | 1.8e-150 | 2048 | 1 |
| chebyshev | sts | 96 | 1024 | 498 | 47 | 22/22/22 | 8.8e-293 | 2.2e-292 | 8.8e-293 | 2.2e-308 | 2.3e-308 | 2.2e-308 | 1.3e-304 | 4096 | 1 |
| chebyshev | sts | 128 | 256 | 716 | 64 | 164+/129+/164+ | 1.4e-55 | 1.6e-55 | 1.4e-55 | 1.1e-76 | 1.2e-76 | 1.1e-76 | 7.5e-72 | 2048 | 1 |
| chebyshev | sts | 128 | 512 | 716 | 64 | 27/27/27 | 1.5e-132 | 2.5e-132 | 1.5e-132 | 8.2e-154 | 1.3e-153 | 8.2e-154 | 6.1e-149 | 2048 | 1 |
| chebyshev | sts | 128 | 1024 | 716 | 64 | 27/27/27 | 1.1e-286 | 2.2e-286 | 1.1e-286 | 5.9e-308 | 6.0e-308 | 5.9e-308 | 9.0e-303 | 4096 | 1 |
| chebyshev | sts | 160 | 256 | 946 | 80 | 168+/134+/168+ | 1.4e-49 | 3.2e-49 | 1.4e-49 | 3.7e-77 | 3.7e-77 | 3.7e-77 | 1.3e-69 | 2048 | 1 |
| chebyshev | sts | 160 | 512 | 946 | 80 | 32/32/32 | 7.1e-127 | 2.9e-126 | 7.1e-127 | 9.6e-154 | 1.0e-153 | 9.6e-154 | 1.8e-146 | 2048 | 1 |
| chebyshev | sts | 160 | 1024 | 946 | 80 | 32/32/32 | 1.1e-280 | 1.7e-280 | 1.1e-280 | 9.4e-308 | 9.8e-308 | 9.4e-308 | 3.2e-301 | 4096 | 1 |
| chebyshev | sts | 192 | 256 | 1184 | 95 | 175+/139+/175+ | 2.1e-43 | 2.2e-43 | 2.1e-43 | 1.2e-76 | 1.3e-76 | 1.2e-76 | 8.9e-68 | 2048 | 1 |
| chebyshev | sts | 192 | 512 | 1184 | 95 | 35/35/35 | 1.2e-120 | 1.2e-120 | 1.2e-120 | 1.0e-153 | 1.0e-153 | 1.0e-153 | 2.2e-145 | 2048 | 1 |
| chebyshev | sts | 192 | 1024 | 1184 | 95 | 35/35/35 | 5.7e-275 | 1.1e-274 | 5.7e-275 | 9.3e-308 | 1.4e-307 | 9.3e-308 | 3.3e-299 | 4096 | 1 |

## Time to solution [s] (all three implementations converged)

| problem | method | n | bits | CPU best [s] | CPU cfg | it | cu_mpc [s] | it | cu_fc [s] | it | fwd cpu | fwd mpc | fwd fc | CPU/fc | CPU/mpc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wilkinson | aberth | 32 | 512 | 0.0066 | big10_bound | 14 | 0.0540 | 14 | 0.0066 | 14 | 1.1e-131 | 4.3e-131 | 4.3e-131 | 1.00 | 0.12 |
| wilkinson | aberth | 32 | 1024 | 0.0105 | big10_bound | 14 | 0.0922 | 14 | 0.0172 | 14 | 8.3e-286 | 1.7e-285 | 1.7e-285 | 0.61 | 0.11 |
| wilkinson | aberth | 64 | 1024 | 0.0687 | big10_bound | 24 | 0.2727 | 24 | 0.0432 | 24 | 2.7e-261 | 7.8e-261 | 7.8e-261 | 1.59 | 0.25 |
| wilkinson | aberth | 96 | 1024 | 0.2700 | big10_bound | 36 | 0.5782 | 36 | 0.0828 | 36 | 6.5e-237 | 2.8e-236 | 2.8e-236 | 3.26 | 0.47 |
| wilkinson | sts | 32 | 512 | 0.0088 | big10_bound | 16 | 0.4005 | 16 | 0.0857 | 16 | 8.4e-132 | 4.3e-131 | 8.4e-132 | 0.10 | 0.02 |
| wilkinson | sts | 32 | 1024 | 0.0291 | big10_bound | 17 | 0.7337 | 17 | 0.2442 | 17 | 5.5e-286 | 1.9e-285 | 5.5e-286 | 0.12 | 0.04 |
| wilkinson | sts | 64 | 1024 | 0.1335 | all20_unbound | 27 | 1.5386 | 27 | 0.7611 | 27 | 1.7e-261 | 4.1e-261 | 1.7e-261 | 0.18 | 0.09 |
| wilkinson | sts | 96 | 1024 | 0.3926 | big10_bound | 41 | 2.7674 | 41 | 1.7431 | 41 | 8.4e-237 | 1.9e-236 | 8.4e-237 | 0.23 | 0.14 |
| chebyshev | aberth | 32 | 256 | 0.0030 | big10_bound | 9 | 0.0228 | 9 | 0.0021 | 9 | 3.8e-73 | 5.5e-73 | 5.5e-73 | 1.45 | 0.13 |
| chebyshev | aberth | 32 | 512 | 0.0038 | all20_bound | 9 | 0.0278 | 9 | 0.0040 | 9 | 1.8e-150 | 6.9e-150 | 6.9e-150 | 0.94 | 0.13 |
| chebyshev | aberth | 32 | 1024 | 0.0071 | all20_unbound | 10 | 0.0489 | 10 | 0.0114 | 10 | 8.1e-305 | 4.1e-304 | 4.1e-304 | 0.63 | 0.15 |
| chebyshev | aberth | 64 | 256 | 0.0171 | all20_unbound | 15 | 0.0626 | 15 | 0.0045 | 15 | 2.0e-67 | 1.7e-67 | 1.7e-67 | 3.83 | 0.27 |
| chebyshev | aberth | 64 | 512 | 0.0240 | big10_bound | 15 | 0.0784 | 15 | 0.0089 | 15 | 6.5e-145 | 2.7e-144 | 2.7e-144 | 2.69 | 0.31 |
| chebyshev | aberth | 64 | 1024 | 0.0368 | big10_bound | 15 | 0.1285 | 15 | 0.0235 | 15 | 1.0e-298 | 1.6e-298 | 1.6e-298 | 1.56 | 0.29 |
| chebyshev | aberth | 96 | 256 | 0.0484 | big10_bound | 19 | 0.0977 | 19 | 0.0066 | 19 | 9.0e-62 | 3.2e-61 | 3.2e-61 | 7.31 | 0.50 |
| chebyshev | aberth | 96 | 512 | 0.0776 | all20_bound | 19 | 0.1245 | 19 | 0.0133 | 19 | 1.1e-138 | 2.2e-138 | 2.2e-138 | 5.85 | 0.62 |
| chebyshev | aberth | 96 | 1024 | 0.1486 | all20_bound | 20 | 0.2374 | 20 | 0.0369 | 20 | 7.7e-293 | 3.1e-292 | 3.1e-292 | 4.03 | 0.63 |
| chebyshev | aberth | 128 | 512 | 0.1750 | big10_bound | 25 | 0.2460 | 25 | 0.0210 | 25 | 1.9e-132 | 2.3e-132 | 2.3e-132 | 8.33 | 0.71 |
| chebyshev | aberth | 128 | 1024 | 0.2819 | big10_bound | 25 | 0.4520 | 25 | 0.0598 | 25 | 8.9e-287 | 1.4e-286 | 1.4e-286 | 4.71 | 0.62 |
| chebyshev | aberth | 160 | 512 | 0.2778 | big10_bound | 30 | 0.3776 | 30 | 0.0286 | 30 | 1.1e-126 | 2.6e-126 | 2.6e-126 | 9.72 | 0.74 |
| chebyshev | aberth | 160 | 1024 | 0.3977 | big10_bound | 30 | 0.7503 | 30 | 0.0859 | 30 | 1.0e-280 | 2.8e-280 | 2.8e-280 | 4.63 | 0.53 |
| chebyshev | aberth | 192 | 512 | 0.4479 | big10_bound | 35 | 0.5680 | 35 | 0.0381 | 35 | 1.9e-120 | 4.0e-120 | 4.0e-120 | 11.76 | 0.79 |
| chebyshev | aberth | 192 | 1024 | 0.7792 | all20_bound | 35 | 1.1736 | 35 | 0.1201 | 35 | 1.1e-274 | 1.4e-274 | 1.4e-274 | 6.49 | 0.66 |
| chebyshev | sts | 32 | 256 | 0.0065 | big10_bound | 10 | 0.1623 | 10 | 0.0221 | 10 | 4.4e-73 | 7.6e-73 | 4.4e-73 | 0.29 | 0.04 |
| chebyshev | sts | 32 | 512 | 0.0101 | big10_bound | 11 | 0.2662 | 11 | 0.0625 | 11 | 2.1e-150 | 4.0e-150 | 2.1e-150 | 0.16 | 0.04 |
| chebyshev | sts | 32 | 1024 | 0.0206 | big10_bound | 11 | 0.4619 | 11 | 0.1637 | 11 | 2.1e-304 | 4.1e-304 | 2.1e-304 | 0.13 | 0.04 |
| chebyshev | sts | 64 | 256 | 0.0235 | big10_bound | 16 | 0.4284 | 16 | 0.0676 | 16 | 1.9e-67 | 6.5e-67 | 1.9e-67 | 0.35 | 0.05 |
| chebyshev | sts | 64 | 512 | 0.0365 | big10_bound | 17 | 0.6170 | 17 | 0.1887 | 17 | 1.8e-144 | 2.5e-144 | 1.8e-144 | 0.19 | 0.06 |
| chebyshev | sts | 64 | 1024 | 0.0793 | all20_unbound | 17 | 1.0071 | 17 | 0.5075 | 17 | 7.1e-299 | 2.0e-298 | 7.1e-299 | 0.16 | 0.08 |
| chebyshev | sts | 96 | 256 | 0.0584 | big10_bound | 22 | 0.5947 | 22 | 0.1326 | 22 | 9.7e-62 | 1.9e-61 | 9.7e-62 | 0.44 | 0.10 |
| chebyshev | sts | 96 | 512 | 0.1052 | big10_bound | 22 | 0.7879 | 22 | 0.3334 | 22 | 1.0e-138 | 2.2e-138 | 1.0e-138 | 0.32 | 0.13 |
| chebyshev | sts | 96 | 1024 | 0.2129 | all20_bound | 22 | 1.2895 | 22 | 1.0044 | 22 | 8.8e-293 | 2.2e-292 | 8.8e-293 | 0.21 | 0.17 |
| chebyshev | sts | 128 | 512 | 0.2067 | big10_bound | 27 | 1.3248 | 27 | 0.5678 | 27 | 1.5e-132 | 2.5e-132 | 1.5e-132 | 0.36 | 0.16 |
| chebyshev | sts | 128 | 1024 | 0.4496 | all20_unbound | 27 | 2.1440 | 27 | 1.6596 | 27 | 1.1e-286 | 2.2e-286 | 1.1e-286 | 0.27 | 0.21 |
| chebyshev | sts | 160 | 512 | 0.3574 | all20_bound | 32 | 1.8129 | 32 | 0.7806 | 32 | 7.1e-127 | 2.9e-126 | 7.1e-127 | 0.46 | 0.20 |
| chebyshev | sts | 160 | 1024 | 0.7712 | all20_bound | 32 | 2.8953 | 32 | 2.2713 | 32 | 1.1e-280 | 1.7e-280 | 1.1e-280 | 0.34 | 0.27 |
| chebyshev | sts | 192 | 512 | 0.5642 | all20_bound | 35 | 2.3291 | 35 | 1.0153 | 35 | 1.2e-120 | 1.2e-120 | 1.2e-120 | 0.56 | 0.24 |
| chebyshev | sts | 192 | 1024 | 1.2176 | all20_unbound | 35 | 3.7265 | 35 | 2.9809 | 35 | 5.7e-275 | 1.1e-274 | 5.7e-275 | 0.41 | 0.33 |

## Throughput: time per iteration [ms] (fixed iteration count, minimum of the repetitions)

CPU = fastest thread configuration for the case; speedup = CPU / GPU.

| problem | method | n | bits | CPU best | CPU cfg | all CPU cfgs (ms/it) | cu_mpc | cu_fc | speedup mpc | speedup fc |
|---|---|---|---|---|---|---|---|---|---|---|
| chebyshev | aberth | 32 | 128 | 0.291 | all20_bound | all20_unbound 0.314; all20_bound 0.291; big10_bound 0.294 | 2.318 | 0.161 | 0.13 | 1.81 |
| chebyshev | aberth | 32 | 256 | 0.327 | big10_bound | all20_unbound 0.337; all20_bound 0.341; big10_bound 0.327 | 2.546 | 0.227 | 0.13 | 1.44 |
| chebyshev | aberth | 32 | 512 | 0.415 | all20_bound | all20_unbound 0.418; all20_bound 0.415; big10_bound 0.418 | 3.177 | 0.437 | 0.13 | 0.95 |
| chebyshev | aberth | 32 | 1024 | 0.698 | big10_bound | all20_unbound 0.752; all20_bound 0.734; big10_bound 0.698 | 5.105 | 1.128 | 0.14 | 0.62 |
| chebyshev | aberth | 64 | 128 | 0.950 | big10_bound | all20_unbound 1.382; all20_bound 1.870; big10_bound 0.950 | 3.225 | 0.203 | 0.29 | 4.68 |
| chebyshev | aberth | 64 | 256 | 1.132 | big10_bound | all20_unbound 1.196; all20_bound 2.097; big10_bound 1.132 | 4.370 | 0.298 | 0.26 | 3.79 |
| chebyshev | aberth | 64 | 1024 | 2.470 | big10_bound | all20_unbound 3.493; all20_bound 3.950; big10_bound 2.470 | 10.686 | 1.617 | 0.23 | 1.53 |
| chebyshev | aberth | 96 | 128 | 3.099 | big10_bound | all20_unbound 3.450; all20_bound 3.572; big10_bound 3.099 | 3.851 | 0.238 | 0.80 | 12.99 |
| chebyshev | aberth | 96 | 256 | 2.728 | big10_bound | all20_unbound 4.195; all20_bound 3.955; big10_bound 2.728 | 5.178 | 0.347 | 0.53 | 7.85 |
| chebyshev | aberth | 96 | 512 | 3.885 | big10_bound | all20_unbound 4.200; all20_bound 3.997; big10_bound 3.885 | 6.608 | 0.701 | 0.59 | 5.54 |
| chebyshev | aberth | 96 | 1024 | 7.128 | all20_bound | all20_unbound 7.667; all20_bound 7.128; big10_bound 7.649 | 11.855 | 1.841 | 0.60 | 3.87 |
| chebyshev | aberth | 128 | 128 | 5.843 | all20_bound | all20_unbound 6.223; all20_bound 5.843; big10_bound 6.367 | 5.661 | 0.268 | 1.03 | 21.79 |
| chebyshev | aberth | 128 | 256 | 6.404 | all20_unbound | all20_unbound 6.404; all20_bound 6.454; big10_bound 6.594 | 7.567 | 0.397 | 0.85 | 16.13 |
| chebyshev | aberth | 128 | 1024 | 11.548 | big10_bound | all20_unbound 11.845; all20_bound 11.854; big10_bound 11.548 | 18.018 | 2.259 | 0.64 | 5.11 |
| chebyshev | aberth | 160 | 128 | 5.904 | big10_bound | all20_unbound 7.935; all20_bound 7.527; big10_bound 5.904 | 6.869 | 0.301 | 0.86 | 19.62 |
| chebyshev | aberth | 160 | 256 | 8.420 | all20_bound | all20_unbound 8.819; all20_bound 8.420; big10_bound 9.708 | 9.365 | 0.449 | 0.90 | 18.74 |
| chebyshev | aberth | 160 | 1024 | 13.316 | big10_bound | all20_unbound 16.349; all20_bound 15.660; big10_bound 13.316 | 24.807 | 2.776 | 0.54 | 4.80 |
| chebyshev | aberth | 192 | 128 | 10.484 | all20_bound | all20_unbound 10.929; all20_bound 10.484; big10_bound 12.527 | 8.597 | 0.337 | 1.22 | 31.12 |
| chebyshev | aberth | 192 | 256 | 10.491 | big10_bound | all20_unbound 11.777; all20_bound 11.485; big10_bound 10.491 | 11.774 | 0.500 | 0.89 | 20.99 |
| chebyshev | aberth | 192 | 512 | 13.968 | all20_bound | all20_unbound 14.764; all20_bound 13.968; big10_bound 16.416 | 16.059 | 1.055 | 0.87 | 13.24 |
| chebyshev | aberth | 192 | 1024 | 22.333 | all20_bound | all20_unbound 22.853; all20_bound 22.333; big10_bound 24.298 | 33.482 | 3.319 | 0.67 | 6.73 |
| wilkinson | aberth | 32 | 128 | 0.317 | big10_bound | all20_unbound 0.332; all20_bound 0.319; big10_bound 0.317 | 2.456 | 0.166 | 0.13 | 1.91 |
| wilkinson | aberth | 32 | 256 | 0.400 | big10_bound | all20_unbound 0.456; all20_bound 0.414; big10_bound 0.400 | 3.195 | 0.240 | 0.13 | 1.67 |
| wilkinson | aberth | 32 | 512 | 0.533 | big10_bound | all20_unbound 0.568; all20_bound 0.607; big10_bound 0.533 | 4.121 | 0.473 | 0.13 | 1.13 |
| wilkinson | aberth | 32 | 1024 | 0.916 | big10_bound | all20_unbound 2.057; all20_bound 2.167; big10_bound 0.916 | 7.179 | 1.247 | 0.13 | 0.73 |
| wilkinson | aberth | 64 | 128 | 0.995 | big10_bound | all20_unbound 1.635; all20_bound 1.468; big10_bound 0.995 | 3.372 | 0.200 | 0.30 | 4.98 |
| wilkinson | aberth | 64 | 256 | 1.141 | big10_bound | all20_unbound 1.940; all20_bound 2.063; big10_bound 1.141 | 4.643 | 0.297 | 0.25 | 3.85 |
| wilkinson | aberth | 64 | 1024 | 2.374 | big10_bound | all20_unbound 3.654; all20_bound 4.261; big10_bound 2.374 | 10.097 | 1.743 | 0.24 | 1.36 |
| wilkinson | aberth | 96 | 128 | 2.841 | big10_bound | all20_unbound 3.690; all20_bound 3.785; big10_bound 2.841 | 4.083 | 0.230 | 0.70 | 12.35 |
| wilkinson | aberth | 96 | 256 | 3.123 | big10_bound | all20_unbound 4.332; all20_bound 4.008; big10_bound 3.123 | 5.664 | 0.353 | 0.55 | 8.86 |
| wilkinson | aberth | 96 | 512 | 4.003 | all20_bound | all20_unbound 4.228; all20_bound 4.003; big10_bound 4.165 | 7.043 | 0.725 | 0.57 | 5.52 |
| wilkinson | aberth | 96 | 1024 | 6.558 | big10_bound | all20_unbound 7.753; all20_bound 7.197; big10_bound 6.558 | 12.112 | 1.959 | 0.54 | 3.35 |
| wilkinson | aberth | 128 | 128 | 5.486 | big10_bound | all20_unbound 6.381; all20_bound 5.865; big10_bound 5.486 | 5.635 | 0.265 | 0.97 | 20.67 |
| wilkinson | aberth | 128 | 256 | 6.523 | all20_bound | all20_unbound 6.952; all20_bound 6.523; big10_bound 6.629 | 7.598 | 0.395 | 0.86 | 16.53 |
| wilkinson | aberth | 128 | 1024 | 9.370 | big10_bound | all20_unbound 12.076; all20_bound 11.575; big10_bound 9.370 | 17.805 | 2.351 | 0.53 | 3.99 |
| wilkinson | aberth | 160 | 128 | 7.262 | all20_bound | all20_unbound 9.354; all20_bound 7.262; big10_bound 8.314 | 7.090 | 0.300 | 1.02 | 24.23 |
| wilkinson | aberth | 160 | 256 | 7.999 | all20_bound | all20_unbound 10.304; all20_bound 7.999; big10_bound 10.265 | 9.717 | 0.448 | 0.82 | 17.84 |
| wilkinson | aberth | 160 | 1024 | 15.246 | all20_bound | all20_unbound 17.217; all20_bound 15.246; big10_bound 15.908 | 25.405 | 2.812 | 0.60 | 5.42 |
| wilkinson | aberth | 192 | 128 | 9.332 | big10_bound | all20_unbound 11.444; all20_bound 10.305; big10_bound 9.332 | 8.590 | 0.335 | 1.09 | 27.90 |
| wilkinson | aberth | 192 | 256 | 11.871 | all20_bound | all20_unbound 12.707; all20_bound 11.871; big10_bound 13.207 | 11.866 | 0.498 | 1.00 | 23.82 |
| wilkinson | aberth | 192 | 512 | 14.125 | all20_bound | all20_unbound 14.663; all20_bound 14.125; big10_bound 15.653 | 16.217 | 1.077 | 0.87 | 13.11 |
| wilkinson | aberth | 192 | 1024 | 21.902 | big10_bound | all20_unbound 22.851; all20_bound 22.453; big10_bound 21.902 | 32.892 | 3.331 | 0.67 | 6.58 |
| chebyshev | sts | 32 | 128 | 0.290 | big10_bound | all20_unbound 0.309; all20_bound 0.308; big10_bound 0.290 | 15.509 | 1.339 | 0.02 | 0.22 |
| chebyshev | sts | 32 | 256 | 0.357 | big10_bound | all20_unbound 0.463; all20_bound 0.478; big10_bound 0.357 | 16.221 | 2.302 | 0.02 | 0.15 |
| chebyshev | sts | 32 | 512 | 0.550 | big10_bound | all20_unbound 1.519; all20_bound 0.897; big10_bound 0.550 | 25.564 | 5.802 | 0.02 | 0.09 |
| chebyshev | sts | 32 | 1024 | 1.910 | big10_bound | all20_unbound 1.954; all20_bound 2.140; big10_bound 1.910 | 46.275 | 15.143 | 0.04 | 0.13 |
| chebyshev | sts | 64 | 128 | 0.976 | big10_bound | all20_unbound 1.867; all20_bound 1.872; big10_bound 0.976 | 21.103 | 2.299 | 0.05 | 0.42 |
| chebyshev | sts | 64 | 256 | 1.189 | big10_bound | all20_unbound 2.062; all20_bound 2.096; big10_bound 1.189 | 25.992 | 3.862 | 0.05 | 0.31 |
| chebyshev | sts | 64 | 1024 | 4.769 | all20_unbound | all20_unbound 4.769; all20_bound 5.731; big10_bound 4.899 | 53.588 | 27.094 | 0.09 | 0.18 |
| chebyshev | sts | 96 | 128 | 2.052 | big10_bound | all20_unbound 2.650; all20_bound 2.634; big10_bound 2.052 | 21.814 | 3.034 | 0.09 | 0.68 |
| chebyshev | sts | 96 | 256 | 2.494 | big10_bound | all20_unbound 3.686; all20_bound 3.668; big10_bound 2.494 | 26.728 | 4.847 | 0.09 | 0.51 |
| chebyshev | sts | 96 | 512 | 4.779 | all20_bound | all20_unbound 5.046; all20_bound 4.779; big10_bound 4.879 | 34.706 | 12.470 | 0.14 | 0.38 |
| chebyshev | sts | 96 | 1024 | 9.478 | all20_bound | all20_unbound 9.990; all20_bound 9.478; big10_bound 9.493 | 55.055 | 35.888 | 0.17 | 0.26 |
| chebyshev | sts | 128 | 128 | 4.040 | big10_bound | all20_unbound 4.937; all20_bound 4.660; big10_bound 4.040 | 31.135 | 3.938 | 0.13 | 1.03 |
| chebyshev | sts | 128 | 256 | 4.494 | big10_bound | all20_unbound 5.724; all20_bound 5.643; big10_bound 4.494 | 37.798 | 6.376 | 0.12 | 0.70 |
| chebyshev | sts | 128 | 1024 | 15.772 | all20_unbound | all20_unbound 15.772; all20_bound 17.323; big10_bound 16.674 | 75.134 | 49.972 | 0.21 | 0.32 |
| chebyshev | sts | 160 | 128 | 5.516 | big10_bound | all20_unbound 6.541; all20_bound 6.204; big10_bound 5.516 | 36.516 | 4.808 | 0.15 | 1.15 |
| chebyshev | sts | 160 | 256 | 7.312 | big10_bound | all20_unbound 7.921; all20_bound 7.757; big10_bound 7.312 | 43.860 | 7.774 | 0.17 | 0.94 |
| chebyshev | sts | 160 | 1024 | 24.053 | all20_bound | all20_unbound 24.065; all20_bound 24.053; big10_bound 25.158 | 88.497 | 59.910 | 0.27 | 0.40 |
| chebyshev | sts | 192 | 128 | 8.821 | all20_bound | all20_unbound 9.128; all20_bound 8.821; big10_bound 8.912 | 41.394 | 5.698 | 0.21 | 1.55 |
| chebyshev | sts | 192 | 256 | 10.575 | all20_bound | all20_unbound 11.114; all20_bound 10.575; big10_bound 10.602 | 49.551 | 9.480 | 0.21 | 1.12 |
| chebyshev | sts | 192 | 512 | 15.967 | all20_bound | all20_unbound 16.000; all20_bound 15.967; big10_bound 16.211 | 66.369 | 24.914 | 0.24 | 0.64 |
| chebyshev | sts | 192 | 1024 | 34.805 | all20_unbound | all20_unbound 34.805; all20_bound 35.167; big10_bound 37.079 | 104.698 | 73.487 | 0.33 | 0.47 |
| wilkinson | sts | 32 | 128 | 0.280 | big10_bound | all20_unbound 0.441; all20_bound 0.295; big10_bound 0.280 | 14.471 | 1.277 | 0.02 | 0.22 |
| wilkinson | sts | 32 | 256 | 0.348 | big10_bound | all20_unbound 0.441; all20_bound 0.491; big10_bound 0.348 | 17.868 | 2.102 | 0.02 | 0.17 |
| wilkinson | sts | 32 | 512 | 0.543 | big10_bound | all20_unbound 0.974; all20_bound 1.094; big10_bound 0.543 | 23.354 | 5.145 | 0.02 | 0.11 |
| wilkinson | sts | 32 | 1024 | 1.423 | big10_bound | all20_unbound 2.096; all20_bound 1.970; big10_bound 1.423 | 38.638 | 14.096 | 0.04 | 0.10 |
| wilkinson | sts | 64 | 128 | 1.067 | big10_bound | all20_unbound 1.894; all20_bound 1.542; big10_bound 1.067 | 21.150 | 2.177 | 0.05 | 0.49 |
| wilkinson | sts | 64 | 256 | 1.164 | big10_bound | all20_unbound 2.111; all20_bound 1.868; big10_bound 1.164 | 26.092 | 3.490 | 0.04 | 0.33 |
| wilkinson | sts | 64 | 1024 | 4.594 | all20_unbound | all20_unbound 4.594; all20_bound 5.722; big10_bound 4.983 | 52.186 | 25.398 | 0.09 | 0.18 |
| wilkinson | sts | 96 | 128 | 1.987 | big10_bound | all20_unbound 2.862; all20_bound 2.725; big10_bound 1.987 | 23.024 | 3.104 | 0.09 | 0.64 |
| wilkinson | sts | 96 | 256 | 2.641 | big10_bound | all20_unbound 3.573; all20_bound 3.720; big10_bound 2.641 | 28.108 | 4.962 | 0.09 | 0.53 |
| wilkinson | sts | 96 | 512 | 4.510 | big10_bound | all20_unbound 4.957; all20_bound 4.852; big10_bound 4.510 | 36.806 | 12.551 | 0.12 | 0.36 |
| wilkinson | sts | 96 | 1024 | 9.726 | all20_bound | all20_unbound 9.945; all20_bound 9.726; big10_bound 9.802 | 58.879 | 36.622 | 0.17 | 0.27 |
| wilkinson | sts | 128 | 128 | 3.615 | big10_bound | all20_unbound 4.766; all20_bound 4.700; big10_bound 3.615 | 31.146 | 4.087 | 0.12 | 0.88 |
| wilkinson | sts | 128 | 256 | 4.985 | big10_bound | all20_unbound 5.577; all20_bound 5.598; big10_bound 4.985 | 37.880 | 6.552 | 0.13 | 0.76 |
| wilkinson | sts | 128 | 1024 | 15.978 | big10_bound | all20_unbound 16.325; all20_bound 16.656; big10_bound 15.978 | 76.285 | 49.805 | 0.21 | 0.32 |
| wilkinson | sts | 160 | 128 | 5.622 | big10_bound | all20_unbound 7.533; all20_bound 5.964; big10_bound 5.622 | 37.053 | 4.861 | 0.15 | 1.16 |
| wilkinson | sts | 160 | 256 | 6.685 | big10_bound | all20_unbound 8.686; all20_bound 7.591; big10_bound 6.685 | 44.970 | 7.953 | 0.15 | 0.84 |
| wilkinson | sts | 160 | 1024 | 24.963 | big10_bound | all20_unbound 25.121; all20_bound 26.446; big10_bound 24.963 | 92.062 | 62.296 | 0.27 | 0.40 |
| wilkinson | sts | 192 | 128 | 8.286 | big10_bound | all20_unbound 9.059; all20_bound 8.862; big10_bound 8.286 | 41.409 | 5.871 | 0.20 | 1.41 |
| wilkinson | sts | 192 | 256 | 10.091 | big10_bound | all20_unbound 10.885; all20_bound 10.796; big10_bound 10.091 | 50.284 | 9.335 | 0.20 | 1.08 |
| wilkinson | sts | 192 | 512 | 15.741 | all20_unbound | all20_unbound 15.741; all20_bound 15.956; big10_bound 15.915 | 66.827 | 24.606 | 0.24 | 0.64 |
| wilkinson | sts | 192 | 1024 | 33.936 | all20_unbound | all20_unbound 33.936; all20_bound 35.462; big10_bound 37.144 | 106.224 | 74.452 | 0.32 | 0.46 |

Fastest CPU configuration, number of cases: all20_bound: 22, all20_unbound: 7, big10_bound: 55

## Sensitivity to the initial values: iterations with the conjugate-symmetric circle (angles 2pi(i+1/2)/n, as in the submitted version)

| problem | method | n | bits | it cpu/mpc/fc (symmetric) | it cpu/mpc/fc (asymmetric, main runs) |
|---|---|---|---|---|---|
| chebyshev | aberth | 32 | 256 | 96/98/98 | 9/9/9 |
| chebyshev | aberth | 32 | 512 | 188/187/187 | 9/9/9 |
| chebyshev | aberth | 32 | 1024 | 371/370/370 | 10/10/10 |
| chebyshev | aberth | 64 | 256 | 94/92/92 | 15/15/15 |
| chebyshev | aberth | 64 | 512 | 185/183/183 | 15/15/15 |
| chebyshev | aberth | 64 | 1024 | 367/364/364 | 15/15/15 |
| chebyshev | aberth | 96 | 256 | 87/90/90 | 19/19/19 |
| chebyshev | aberth | 96 | 512 | 181/180/180 | 19/19/19 |
| chebyshev | aberth | 96 | 1024 | 363/364/364 | 20/20/20 |
| chebyshev | aberth | 128 | 512 | 176/175/175 | 25/25/25 |
| chebyshev | aberth | 128 | 1024 | 359/358/358 | 25/25/25 |
| chebyshev | aberth | 160 | 512 | 173/172/172 | 30/30/30 |
| chebyshev | aberth | 160 | 1024 | 356/355/355 | 30/30/30 |
| chebyshev | aberth | 192 | 512 | 169/168/168 | 35/35/35 |
| chebyshev | aberth | 192 | 1024 | 351/352/352 | 35/35/35 |
| wilkinson | aberth | 32 | 512 | 172/173/173 | 14/14/14 |
| wilkinson | aberth | 32 | 1024 | 353/356/356 | 14/14/14 |
| wilkinson | aberth | 64 | 1024 | 331/328/328 | 24/24/24 |
| wilkinson | aberth | 96 | 1024 | 314/313/313 | 36/36/36 |
| chebyshev | sts | 32 | 256 | 15/15/15 | 10/10/10 |
| chebyshev | sts | 32 | 512 | 23/23/23 | 11/11/11 |
| chebyshev | sts | 32 | 1024 | 38/38/38 | 11/11/11 |
| chebyshev | sts | 64 | 256 | 19/19/19 | 16/16/16 |
| chebyshev | sts | 64 | 512 | 26/26/26 | 17/17/17 |
| chebyshev | sts | 64 | 1024 | 39/39/39 | 17/17/17 |
| chebyshev | sts | 96 | 256 | 22/22/22 | 22/22/22 |
| chebyshev | sts | 96 | 512 | 27/27/27 | 22/22/22 |
| chebyshev | sts | 96 | 1024 | 39/39/39 | 22/22/22 |
| chebyshev | sts | 128 | 512 | 30/30/30 | 27/27/27 |
| chebyshev | sts | 128 | 1024 | 41/41/41 | 27/27/27 |
| chebyshev | sts | 160 | 512 | 33/33/33 | 32/32/32 |
| chebyshev | sts | 160 | 1024 | 44/44/44 | 32/32/32 |
| chebyshev | sts | 192 | 512 | 36/36/36 | 35/35/35 |
| chebyshev | sts | 192 | 1024 | 47/47/47 | 35/35/35 |
| wilkinson | sts | 32 | 512 | 145/145/145 | 16/16/16 |
| wilkinson | sts | 32 | 1024 | 298/298/298 | 17/17/17 |
| wilkinson | sts | 64 | 1024 | 279/281/279 | 27/27/27 |
| wilkinson | sts | 96 | 1024 | 263/263/263 | 41/41/41 |
