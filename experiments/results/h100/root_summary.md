# Root-finding results: results/h100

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
| wilkinson | aberth | 32 | 512 | 0.0113 | t20_unbound | 14 | 0.0679 | 14 | 0.0108 | 14 | 1.1e-131 | 4.3e-131 | 4.3e-131 | 1.05 | 0.17 |
| wilkinson | aberth | 32 | 1024 | 0.0142 | t20_unbound | 14 | 0.1157 | 14 | 0.0271 | 14 | 8.3e-286 | 1.7e-285 | 1.7e-285 | 0.52 | 0.12 |
| wilkinson | aberth | 64 | 1024 | 0.0573 | t32_close | 24 | 0.3101 | 24 | 0.0650 | 24 | 2.7e-261 | 7.8e-261 | 7.8e-261 | 0.88 | 0.18 |
| wilkinson | aberth | 96 | 1024 | 0.1409 | t32_spread | 36 | 0.6147 | 36 | 0.1261 | 36 | 6.5e-237 | 2.8e-236 | 2.8e-236 | 1.12 | 0.23 |
| wilkinson | sts | 32 | 512 | 0.0095 | t20_unbound | 16 | 0.4800 | 16 | 0.1500 | 16 | 8.4e-132 | 4.3e-131 | 8.4e-132 | 0.06 | 0.02 |
| wilkinson | sts | 32 | 1024 | 0.0180 | t20_unbound | 17 | 0.8626 | 17 | 0.4667 | 17 | 5.5e-286 | 1.9e-285 | 5.5e-286 | 0.04 | 0.02 |
| wilkinson | sts | 64 | 1024 | 0.0567 | t32_spread | 27 | 1.6965 | 27 | 1.4509 | 27 | 1.7e-261 | 4.1e-261 | 1.7e-261 | 0.04 | 0.03 |
| wilkinson | sts | 96 | 1024 | 0.1854 | t32_close | 41 | 2.9001 | 41 | 3.1584 | 41 | 8.4e-237 | 1.9e-236 | 8.4e-237 | 0.06 | 0.06 |
| chebyshev | aberth | 32 | 256 | 0.0052 | t20_unbound | 9 | 0.0282 | 9 | 0.0032 | 9 | 3.8e-73 | 5.5e-73 | 5.5e-73 | 1.61 | 0.18 |
| chebyshev | aberth | 32 | 512 | 0.0061 | t20_unbound | 9 | 0.0352 | 9 | 0.0064 | 9 | 1.8e-150 | 6.9e-150 | 6.9e-150 | 0.94 | 0.17 |
| chebyshev | aberth | 32 | 1024 | 0.0096 | t20_unbound | 10 | 0.0625 | 10 | 0.0177 | 10 | 8.1e-305 | 4.1e-304 | 4.1e-304 | 0.54 | 0.15 |
| chebyshev | aberth | 64 | 256 | 0.0206 | t32_close | 15 | 0.0707 | 15 | 0.0069 | 15 | 2.0e-67 | 1.7e-67 | 1.7e-67 | 2.99 | 0.29 |
| chebyshev | aberth | 64 | 512 | 0.0225 | t32_spread | 15 | 0.0879 | 15 | 0.0148 | 15 | 6.5e-145 | 2.7e-144 | 2.7e-144 | 1.53 | 0.26 |
| chebyshev | aberth | 64 | 1024 | 0.0260 | t32_spread | 15 | 0.1407 | 15 | 0.0370 | 15 | 1.0e-298 | 1.6e-298 | 1.6e-298 | 0.70 | 0.18 |
| chebyshev | aberth | 96 | 256 | 0.0426 | t32_close | 19 | 0.1100 | 19 | 0.0100 | 19 | 9.0e-62 | 3.2e-61 | 3.2e-61 | 4.24 | 0.39 |
| chebyshev | aberth | 96 | 512 | 0.0495 | t32_spread | 19 | 0.1348 | 19 | 0.0216 | 19 | 1.1e-138 | 2.2e-138 | 2.2e-138 | 2.29 | 0.37 |
| chebyshev | aberth | 96 | 1024 | 0.0704 | t32_spread | 20 | 0.2271 | 20 | 0.0594 | 20 | 7.7e-293 | 3.1e-292 | 3.1e-292 | 1.19 | 0.31 |
| chebyshev | aberth | 128 | 512 | 0.1130 | t32_close | 25 | 0.2344 | 25 | 0.0350 | 25 | 1.9e-132 | 2.3e-132 | 2.3e-132 | 3.23 | 0.48 |
| chebyshev | aberth | 128 | 1024 | 0.1561 | t32_close | 25 | 0.3703 | 25 | 0.0941 | 25 | 8.9e-287 | 1.4e-286 | 1.4e-286 | 1.66 | 0.42 |
| chebyshev | aberth | 160 | 512 | 0.1995 | t32_close | 30 | 0.3319 | 30 | 0.0472 | 30 | 1.1e-126 | 2.6e-126 | 2.6e-126 | 4.23 | 0.60 |
| chebyshev | aberth | 160 | 1024 | 0.2961 | t32_spread | 30 | 0.5332 | 30 | 0.1320 | 30 | 1.0e-280 | 2.8e-280 | 2.8e-280 | 2.24 | 0.56 |
| chebyshev | aberth | 192 | 512 | 0.3588 | t32_spread | 35 | 0.4702 | 35 | 0.0632 | 35 | 1.9e-120 | 4.0e-120 | 4.0e-120 | 5.67 | 0.76 |
| chebyshev | aberth | 192 | 1024 | 0.4846 | t32_spread | 35 | 0.7455 | 35 | 0.1791 | 35 | 1.1e-274 | 1.4e-274 | 1.4e-274 | 2.71 | 0.65 |
| chebyshev | sts | 32 | 256 | 0.0046 | t20_unbound | 10 | 0.1883 | 10 | 0.0341 | 10 | 4.4e-73 | 7.6e-73 | 4.4e-73 | 0.14 | 0.02 |
| chebyshev | sts | 32 | 512 | 0.0066 | t20_unbound | 11 | 0.3158 | 11 | 0.1080 | 11 | 2.1e-150 | 4.0e-150 | 2.1e-150 | 0.06 | 0.02 |
| chebyshev | sts | 32 | 1024 | 0.0123 | t20_unbound | 11 | 0.5420 | 11 | 0.3120 | 11 | 2.1e-304 | 4.1e-304 | 2.1e-304 | 0.04 | 0.02 |
| chebyshev | sts | 64 | 256 | 0.0195 | t32_spread | 16 | 0.4451 | 16 | 0.1054 | 16 | 1.9e-67 | 6.5e-67 | 1.9e-67 | 0.18 | 0.04 |
| chebyshev | sts | 64 | 512 | 0.0214 | t32_close | 17 | 0.6574 | 17 | 0.3223 | 17 | 1.8e-144 | 2.5e-144 | 1.8e-144 | 0.07 | 0.03 |
| chebyshev | sts | 64 | 1024 | 0.0348 | t32_close | 17 | 1.0730 | 17 | 0.9449 | 17 | 7.1e-299 | 2.0e-298 | 7.1e-299 | 0.04 | 0.03 |
| chebyshev | sts | 96 | 256 | 0.0382 | t32_close | 22 | 0.6348 | 22 | 0.1998 | 22 | 9.7e-62 | 1.9e-61 | 9.7e-62 | 0.19 | 0.06 |
| chebyshev | sts | 96 | 512 | 0.0512 | t32_close | 22 | 0.8483 | 22 | 0.5302 | 22 | 1.0e-138 | 2.2e-138 | 1.0e-138 | 0.10 | 0.06 |
| chebyshev | sts | 96 | 1024 | 0.0996 | t32_close | 22 | 1.3323 | 22 | 1.6910 | 22 | 8.8e-293 | 2.2e-292 | 8.8e-293 | 0.06 | 0.07 |
| chebyshev | sts | 128 | 512 | 0.1098 | t32_close | 27 | 1.2836 | 27 | 0.8814 | 27 | 1.5e-132 | 2.5e-132 | 1.5e-132 | 0.12 | 0.09 |
| chebyshev | sts | 128 | 1024 | 0.2153 | t32_spread | 27 | 2.0514 | 27 | 2.7694 | 27 | 1.1e-286 | 2.2e-286 | 1.1e-286 | 0.08 | 0.10 |
| chebyshev | sts | 160 | 512 | 0.2022 | t32_close | 32 | 1.8007 | 32 | 1.1813 | 32 | 7.1e-127 | 2.9e-126 | 7.1e-127 | 0.17 | 0.11 |
| chebyshev | sts | 160 | 1024 | 0.3975 | t32_spread | 32 | 2.8372 | 32 | 3.8396 | 32 | 1.1e-280 | 1.7e-280 | 1.1e-280 | 0.10 | 0.14 |
| chebyshev | sts | 192 | 512 | 0.3173 | t32_spread | 35 | 2.2665 | 35 | 1.5849 | 35 | 1.2e-120 | 1.2e-120 | 1.2e-120 | 0.20 | 0.14 |
| chebyshev | sts | 192 | 1024 | 0.6236 | t32_close | 35 | 3.3938 | 35 | 5.0685 | 35 | 5.7e-275 | 1.1e-274 | 5.7e-275 | 0.12 | 0.18 |

## Throughput: time per iteration [ms] (fixed iteration count, minimum of the repetitions)

CPU = fastest thread configuration for the case; speedup = CPU / GPU.

| problem | method | n | bits | CPU best | CPU cfg | all CPU cfgs (ms/it) | cu_mpc | cu_fc | speedup mpc | speedup fc |
|---|---|---|---|---|---|---|---|---|---|---|
| chebyshev | aberth | 32 | 128 | 0.506 | t32_spread | t20_unbound 0.594; t16_close 0.555; t20_spread 0.630; t32_close 0.516; t32_spread 0.506 | 2.904 | 0.244 | 0.17 | 2.08 |
| chebyshev | aberth | 32 | 256 | 0.483 | t32_spread | t20_unbound 0.635; t16_close 0.562; t20_spread 0.643; t32_close 0.515; t32_spread 0.483 | 3.115 | 0.365 | 0.16 | 1.32 |
| chebyshev | aberth | 32 | 512 | 0.554 | t32_spread | t20_unbound 0.700; t16_close 0.600; t20_spread 0.672; t32_close 0.555; t32_spread 0.554 | 3.996 | 0.730 | 0.14 | 0.76 |
| chebyshev | aberth | 32 | 1024 | 0.616 | t32_spread | t20_unbound 1.017; t16_close 0.705; t20_spread 0.865; t32_close 0.616; t32_spread 0.616 | 6.473 | 1.804 | 0.10 | 0.34 |
| chebyshev | aberth | 64 | 128 | 0.992 | t32_close | t20_unbound 2.421; t16_close 1.395; t20_spread 1.453; t32_close 0.992; t32_spread 1.006 | 3.819 | 0.306 | 0.26 | 3.25 |
| chebyshev | aberth | 64 | 256 | 1.047 | t32_close | t20_unbound 2.599; t16_close 1.570; t20_spread 1.581; t32_close 1.047; t32_spread 1.121 | 4.955 | 0.468 | 0.21 | 2.24 |
| chebyshev | aberth | 64 | 1024 | 1.660 | t32_spread | t20_unbound 3.662; t16_close 2.673; t20_spread 2.707; t32_close 1.664; t32_spread 1.660 | 11.839 | 2.506 | 0.14 | 0.66 |
| chebyshev | aberth | 96 | 128 | 1.968 | t32_spread | t20_unbound 5.550; t16_close 3.060; t20_spread 3.325; t32_close 2.136; t32_spread 1.968 | 4.558 | 0.344 | 0.43 | 5.73 |
| chebyshev | aberth | 96 | 256 | 2.218 | t32_close | t20_unbound 3.967; t16_close 3.549; t20_spread 3.680; t32_close 2.218; t32_spread 2.224 | 5.843 | 0.531 | 0.38 | 4.18 |
| chebyshev | aberth | 96 | 512 | 2.507 | t32_spread | t20_unbound 6.562; t16_close 4.112; t20_spread 4.306; t32_close 2.510; t32_spread 2.507 | 7.198 | 1.141 | 0.35 | 2.20 |
| chebyshev | aberth | 96 | 1024 | 3.510 | t32_close | t20_unbound 5.979; t16_close 5.929; t20_spread 5.590; t32_close 3.510; t32_spread 3.522 | 11.357 | 2.969 | 0.31 | 1.18 |
| chebyshev | aberth | 128 | 128 | 3.676 | t32_close | t20_unbound 6.898; t16_close 5.475; t20_spread 5.595; t32_close 3.676; t32_spread 3.743 | 5.976 | 0.392 | 0.62 | 9.38 |
| chebyshev | aberth | 128 | 256 | 3.934 | t32_spread | t20_unbound 9.907; t16_close 6.291; t20_spread 6.407; t32_close 3.963; t32_spread 3.934 | 7.626 | 0.608 | 0.52 | 6.47 |
| chebyshev | aberth | 128 | 1024 | 6.308 | t32_spread | t20_unbound 14.477; t16_close 10.509; t20_spread 9.795; t32_close 6.346; t32_spread 6.308 | 14.669 | 3.680 | 0.43 | 1.71 |
| chebyshev | aberth | 160 | 128 | 5.499 | t32_spread | t20_unbound 10.272; t16_close 8.384; t20_spread 9.321; t32_close 5.567; t32_spread 5.499 | 7.122 | 0.431 | 0.77 | 12.77 |
| chebyshev | aberth | 160 | 256 | 6.019 | t32_close | t20_unbound 14.750; t16_close 9.584; t20_spread 9.552; t32_close 6.019; t32_spread 6.053 | 9.209 | 0.685 | 0.65 | 8.79 |
| chebyshev | aberth | 160 | 1024 | 9.615 | t32_close | t20_unbound 15.957; t16_close 16.359; t20_spread 15.806; t32_close 9.615; t32_spread 9.840 | 17.262 | 4.256 | 0.56 | 2.26 |
| chebyshev | aberth | 192 | 128 | 7.570 | t32_close | t20_unbound 15.041; t16_close 12.098; t20_spread 13.753; t32_close 7.570; t32_spread 7.603 | 8.895 | 0.479 | 0.85 | 15.79 |
| chebyshev | aberth | 192 | 256 | 8.243 | t32_spread | t20_unbound 24.515; t16_close 13.725; t20_spread 14.584; t32_close 8.466; t32_spread 8.243 | 11.266 | 0.774 | 0.73 | 10.65 |
| chebyshev | aberth | 192 | 512 | 9.850 | t32_close | t20_unbound 26.387; t16_close 15.582; t20_spread 16.568; t32_close 9.850; t32_spread 10.136 | 13.295 | 1.768 | 0.74 | 5.57 |
| chebyshev | aberth | 192 | 1024 | 13.992 | t32_spread | t20_unbound 23.547; t16_close 23.340; t20_spread 21.947; t32_close 14.144; t32_spread 13.992 | 20.996 | 4.830 | 0.67 | 2.90 |
| wilkinson | aberth | 32 | 128 | 0.525 | t32_spread | t20_unbound 0.696; t16_close 0.570; t20_spread 0.589; t32_close 0.534; t32_spread 0.525 | 3.070 | 0.259 | 0.17 | 2.02 |
| wilkinson | aberth | 32 | 256 | 0.552 | t32_close | t20_unbound 0.714; t16_close 0.589; t20_spread 0.661; t32_close 0.552; t32_spread 0.554 | 3.926 | 0.385 | 0.14 | 1.43 |
| wilkinson | aberth | 32 | 512 | 0.574 | t32_close | t20_unbound 0.804; t16_close 0.655; t20_spread 0.721; t32_close 0.574; t32_spread 0.589 | 5.176 | 0.777 | 0.11 | 0.74 |
| wilkinson | aberth | 32 | 1024 | 0.650 | t32_spread | t20_unbound 1.135; t16_close 0.957; t20_spread 1.076; t32_close 0.659; t32_spread 0.650 | 9.057 | 1.974 | 0.07 | 0.33 |
| wilkinson | aberth | 64 | 128 | 1.011 | t32_close | t20_unbound 1.787; t16_close 1.354; t20_spread 1.389; t32_close 1.011; t32_spread 1.012 | 4.005 | 0.299 | 0.25 | 3.38 |
| wilkinson | aberth | 64 | 256 | 1.147 | t32_close | t20_unbound 1.977; t16_close 1.598; t20_spread 1.560; t32_close 1.147; t32_spread 1.186 | 5.312 | 0.455 | 0.22 | 2.52 |
| wilkinson | aberth | 64 | 1024 | 1.655 | t32_close | t20_unbound 3.092; t16_close 2.735; t20_spread 2.692; t32_close 1.655; t32_spread 1.704 | 11.374 | 2.644 | 0.15 | 0.63 |
| wilkinson | aberth | 96 | 128 | 2.133 | t32_close | t20_unbound 3.848; t16_close 3.122; t20_spread 3.289; t32_close 2.133; t32_spread 2.184 | 4.720 | 0.344 | 0.45 | 6.21 |
| wilkinson | aberth | 96 | 256 | 2.212 | t32_spread | t20_unbound 4.224; t16_close 3.534; t20_spread 3.689; t32_close 2.229; t32_spread 2.212 | 6.251 | 0.537 | 0.35 | 4.12 |
| wilkinson | aberth | 96 | 512 | 2.614 | t32_spread | t20_unbound 6.604; t16_close 4.090; t20_spread 4.229; t32_close 2.616; t32_spread 2.614 | 7.643 | 1.178 | 0.34 | 2.22 |
| wilkinson | aberth | 96 | 1024 | 3.616 | t32_close | t20_unbound 5.963; t16_close 5.921; t20_spread 5.942; t32_close 3.616; t32_spread 3.620 | 11.849 | 3.088 | 0.31 | 1.17 |
| wilkinson | aberth | 128 | 128 | 3.483 | t32_spread | t20_unbound 7.062; t16_close 5.282; t20_spread 5.600; t32_close 3.551; t32_spread 3.483 | 5.944 | 0.387 | 0.59 | 9.00 |
| wilkinson | aberth | 128 | 256 | 3.972 | t32_spread | t20_unbound 7.303; t16_close 6.087; t20_spread 6.128; t32_close 4.006; t32_spread 3.972 | 7.576 | 0.596 | 0.52 | 6.67 |
| wilkinson | aberth | 128 | 1024 | 6.176 | t32_close | t20_unbound 10.985; t16_close 10.439; t20_spread 9.902; t32_close 6.176; t32_spread 6.365 | 14.824 | 3.678 | 0.42 | 1.68 |
| wilkinson | aberth | 160 | 128 | 5.418 | t32_spread | t20_unbound 14.772; t16_close 8.400; t20_spread 9.396; t32_close 5.852; t32_spread 5.418 | 7.329 | 0.427 | 0.74 | 12.68 |
| wilkinson | aberth | 160 | 256 | 6.013 | t32_spread | t20_unbound 10.435; t16_close 9.546; t20_spread 9.573; t32_close 6.212; t32_spread 6.013 | 9.520 | 0.682 | 0.63 | 8.82 |
| wilkinson | aberth | 160 | 1024 | 9.389 | t32_close | t20_unbound 16.491; t16_close 16.484; t20_spread 15.112; t32_close 9.389; t32_spread 9.644 | 17.864 | 4.279 | 0.53 | 2.19 |
| wilkinson | aberth | 192 | 128 | 7.626 | t32_close | t20_unbound 15.001; t16_close 12.130; t20_spread 13.513; t32_close 7.626; t32_spread 7.792 | 8.680 | 0.464 | 0.88 | 16.45 |
| wilkinson | aberth | 192 | 256 | 8.787 | t32_close | t20_unbound 15.337; t16_close 13.753; t20_spread 14.624; t32_close 8.787; t32_spread 8.828 | 11.188 | 0.754 | 0.79 | 11.66 |
| wilkinson | aberth | 192 | 512 | 9.795 | t32_spread | t20_unbound 28.677; t16_close 15.853; t20_spread 17.053; t32_close 9.891; t32_spread 9.795 | 13.260 | 1.772 | 0.74 | 5.53 |
| wilkinson | aberth | 192 | 1024 | 13.519 | t32_close | t20_unbound 32.283; t16_close 22.977; t20_spread 22.549; t32_close 13.519; t32_spread 13.959 | 21.074 | 4.904 | 0.64 | 2.76 |
| chebyshev | sts | 32 | 128 | 0.420 | t20_unbound | t20_unbound 0.420; t16_close 0.819; t20_spread 0.838; t32_close 0.664; t32_spread 0.666 | 18.659 | 2.025 | 0.02 | 0.21 |
| chebyshev | sts | 32 | 256 | 0.438 | t20_unbound | t20_unbound 0.438; t16_close 0.840; t20_spread 0.833; t32_close 0.723; t32_spread 0.718 | 18.764 | 3.560 | 0.02 | 0.12 |
| chebyshev | sts | 32 | 512 | 0.607 | t20_unbound | t20_unbound 0.607; t16_close 0.907; t20_spread 0.895; t32_close 0.800; t32_spread 0.788 | 30.268 | 10.035 | 0.02 | 0.06 |
| chebyshev | sts | 32 | 1024 | 0.905 | t32_spread | t20_unbound 1.133; t16_close 1.112; t20_spread 1.125; t32_close 0.907; t32_spread 0.905 | 54.192 | 28.873 | 0.02 | 0.03 |
| chebyshev | sts | 64 | 128 | 0.939 | t32_close | t20_unbound 1.416; t16_close 1.367; t20_spread 1.370; t32_close 0.939; t32_spread 0.946 | 21.926 | 3.449 | 0.04 | 0.27 |
| chebyshev | sts | 64 | 256 | 0.971 | t32_spread | t20_unbound 1.591; t16_close 1.546; t20_spread 1.549; t32_close 0.977; t32_spread 0.971 | 26.941 | 6.056 | 0.04 | 0.16 |
| chebyshev | sts | 64 | 1024 | 2.046 | t32_spread | t20_unbound 4.059; t16_close 4.022; t20_spread 4.048; t32_close 2.046; t32_spread 2.046 | 56.170 | 51.475 | 0.04 | 0.04 |
| chebyshev | sts | 96 | 128 | 1.536 | t32_close | t20_unbound 2.673; t16_close 2.986; t20_spread 2.533; t32_close 1.536; t32_spread 1.536 | 23.495 | 4.564 | 0.07 | 0.34 |
| chebyshev | sts | 96 | 256 | 1.734 | t32_spread | t20_unbound 2.978; t16_close 3.392; t20_spread 2.864; t32_close 1.736; t32_spread 1.734 | 28.467 | 7.697 | 0.06 | 0.23 |
| chebyshev | sts | 96 | 512 | 2.326 | t32_spread | t20_unbound 3.942; t16_close 4.582; t20_spread 3.847; t32_close 2.333; t32_spread 2.326 | 37.477 | 19.835 | 0.06 | 0.12 |
| chebyshev | sts | 96 | 1024 | 4.535 | t32_spread | t20_unbound 7.595; t16_close 8.955; t20_spread 7.491; t32_close 4.536; t32_spread 4.535 | 56.974 | 66.433 | 0.08 | 0.07 |
| chebyshev | sts | 128 | 128 | 2.687 | t32_spread | t20_unbound 5.116; t16_close 5.242; t20_spread 4.609; t32_close 2.692; t32_spread 2.687 | 29.470 | 6.019 | 0.09 | 0.45 |
| chebyshev | sts | 128 | 256 | 3.036 | t32_spread | t20_unbound 5.486; t16_close 5.955; t20_spread 5.258; t32_close 3.039; t32_spread 3.036 | 35.335 | 10.226 | 0.09 | 0.30 |
| chebyshev | sts | 128 | 1024 | 8.000 | t32_close | t20_unbound 14.121; t16_close 15.830; t20_spread 13.896; t32_close 8.000; t32_spread 8.004 | 69.507 | 88.491 | 0.12 | 0.09 |
| chebyshev | sts | 160 | 128 | 4.139 | t32_spread | t20_unbound 6.911; t16_close 8.164; t20_spread 6.747; t32_close 4.142; t32_spread 4.139 | 39.846 | 7.247 | 0.10 | 0.57 |
| chebyshev | sts | 160 | 256 | 4.685 | t32_spread | t20_unbound 8.446; t16_close 9.221; t20_spread 7.498; t32_close 4.696; t32_spread 4.685 | 46.290 | 12.223 | 0.10 | 0.38 |
| chebyshev | sts | 160 | 1024 | 12.498 | t32_spread | t20_unbound 20.902; t16_close 24.662; t20_spread 19.862; t32_close 12.584; t32_spread 12.498 | 84.257 | 105.349 | 0.15 | 0.12 |
| chebyshev | sts | 192 | 128 | 5.957 | t32_spread | t20_unbound 10.355; t16_close 11.769; t20_spread 9.905; t32_close 5.981; t32_spread 5.957 | 45.834 | 8.615 | 0.13 | 0.69 |
| chebyshev | sts | 192 | 256 | 6.769 | t32_spread | t20_unbound 11.662; t16_close 13.300; t20_spread 11.157; t32_close 6.792; t32_spread 6.769 | 53.250 | 14.805 | 0.13 | 0.46 |
| chebyshev | sts | 192 | 512 | 9.071 | t32_close | t20_unbound 17.192; t16_close 18.069; t20_spread 15.077; t32_close 9.071; t32_spread 9.081 | 64.490 | 38.823 | 0.14 | 0.23 |
| chebyshev | sts | 192 | 1024 | 17.845 | t32_spread | t20_unbound 29.964; t16_close 35.471; t20_spread 29.686; t32_close 17.852; t32_spread 17.845 | 96.083 | 130.116 | 0.19 | 0.14 |
| wilkinson | sts | 32 | 128 | 0.392 | t20_unbound | t20_unbound 0.392; t16_close 0.817; t20_spread 0.826; t32_close 0.643; t32_spread 0.641 | 17.467 | 1.929 | 0.02 | 0.20 |
| wilkinson | sts | 32 | 256 | 0.448 | t20_unbound | t20_unbound 0.448; t16_close 1.265; t20_spread 0.822; t32_close 0.726; t32_spread 0.635 | 21.172 | 3.232 | 0.02 | 0.14 |
| wilkinson | sts | 32 | 512 | 0.600 | t20_unbound | t20_unbound 0.600; t16_close 0.886; t20_spread 0.905; t32_close 0.787; t32_spread 0.796 | 27.938 | 8.990 | 0.02 | 0.07 |
| wilkinson | sts | 32 | 1024 | 0.871 | t32_close | t20_unbound 1.056; t16_close 1.060; t20_spread 1.074; t32_close 0.871; t32_spread 0.880 | 45.079 | 26.877 | 0.02 | 0.03 |
| wilkinson | sts | 64 | 128 | 0.932 | t32_spread | t20_unbound 1.315; t16_close 1.321; t20_spread 1.289; t32_close 0.934; t32_spread 0.932 | 22.033 | 3.255 | 0.04 | 0.29 |
| wilkinson | sts | 64 | 256 | 0.935 | t32_close | t20_unbound 1.510; t16_close 1.530; t20_spread 1.498; t32_close 0.935; t32_spread 0.966 | 26.334 | 5.335 | 0.04 | 0.18 |
| wilkinson | sts | 64 | 1024 | 2.038 | t32_close | t20_unbound 4.031; t16_close 3.985; t20_spread 3.957; t32_close 2.038; t32_spread 2.042 | 56.183 | 48.000 | 0.04 | 0.04 |
| wilkinson | sts | 96 | 128 | 1.499 | t32_close | t20_unbound 2.689; t16_close 2.900; t20_spread 2.457; t32_close 1.499; t32_spread 1.536 | 24.319 | 4.709 | 0.06 | 0.32 |
| wilkinson | sts | 96 | 256 | 1.717 | t32_close | t20_unbound 2.896; t16_close 3.341; t20_spread 2.831; t32_close 1.717; t32_spread 1.726 | 29.446 | 7.852 | 0.06 | 0.22 |
| wilkinson | sts | 96 | 512 | 2.295 | t32_spread | t20_unbound 3.955; t16_close 4.517; t20_spread 3.804; t32_close 2.297; t32_spread 2.295 | 39.156 | 20.466 | 0.06 | 0.11 |
| wilkinson | sts | 96 | 1024 | 4.502 | t32_spread | t20_unbound 7.489; t16_close 8.888; t20_spread 7.462; t32_close 4.517; t32_spread 4.502 | 60.518 | 67.790 | 0.07 | 0.07 |
| wilkinson | sts | 128 | 128 | 2.618 | t32_close | t20_unbound 4.828; t16_close 5.095; t20_spread 4.520; t32_close 2.618; t32_spread 2.638 | 29.336 | 6.089 | 0.09 | 0.43 |
| wilkinson | sts | 128 | 256 | 2.969 | t32_spread | t20_unbound 5.203; t16_close 5.861; t20_spread 5.123; t32_close 2.973; t32_spread 2.969 | 35.375 | 10.017 | 0.08 | 0.30 |
| wilkinson | sts | 128 | 1024 | 7.932 | t32_spread | t20_unbound 14.000; t16_close 15.706; t20_spread 13.777; t32_close 7.950; t32_spread 7.932 | 71.022 | 87.819 | 0.11 | 0.09 |
| wilkinson | sts | 160 | 128 | 4.137 | t32_close | t20_unbound 7.204; t16_close 7.943; t20_spread 6.447; t32_close 4.137; t32_spread 4.167 | 39.921 | 7.373 | 0.10 | 0.56 |
| wilkinson | sts | 160 | 256 | 4.608 | t32_close | t20_unbound 7.646; t16_close 9.068; t20_spread 7.322; t32_close 4.608; t32_spread 4.628 | 47.660 | 12.516 | 0.10 | 0.37 |
| wilkinson | sts | 160 | 1024 | 12.357 | t32_spread | t20_unbound 20.107; t16_close 24.455; t20_spread 19.650; t32_close 12.371; t32_spread 12.357 | 87.962 | 108.701 | 0.14 | 0.11 |
| wilkinson | sts | 192 | 128 | 5.844 | t32_close | t20_unbound 10.026; t16_close 11.435; t20_spread 9.578; t32_close 5.844; t32_spread 5.951 | 45.234 | 8.993 | 0.13 | 0.65 |
| wilkinson | sts | 192 | 256 | 6.593 | t32_spread | t20_unbound 13.081; t16_close 12.976; t20_spread 10.935; t32_close 6.612; t32_spread 6.593 | 53.233 | 14.733 | 0.12 | 0.45 |
| wilkinson | sts | 192 | 512 | 8.915 | t32_close | t20_unbound 15.563; t16_close 17.680; t20_spread 14.871; t32_close 8.915; t32_spread 8.996 | 65.130 | 38.384 | 0.14 | 0.23 |
| wilkinson | sts | 192 | 1024 | 17.724 | t32_close | t20_unbound 29.803; t16_close 35.320; t20_spread 29.525; t32_close 17.724; t32_spread 17.765 | 97.340 | 130.230 | 0.18 | 0.14 |

Fastest CPU configuration, number of cases: t20_unbound: 6, t32_close: 36, t32_spread: 42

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
