"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState, useEffect } from "react";

export function Header() {
    const pathname = usePathname();
    const [visionApiHealthy, setVisionApiHealthy] = useState<boolean>(false);

    useEffect(() => {
        const checkVisionApi = async () => {
            try {
                const res = await fetch('http://localhost:8000/health', {
                    method: 'GET',
                    signal: AbortSignal.timeout(3000)
                });
                setVisionApiHealthy(res.ok);
            } catch (e) {
                setVisionApiHealthy(false);
            }
        };

        // Check immediately and then every 5 seconds
        checkVisionApi();
        const interval = setInterval(checkVisionApi, 5000);
        return () => clearInterval(interval);
    }, []);

    const isActive = (path: string) => {
        return pathname === path ? "bg-zinc-800 text-white" : "text-zinc-400 hover:text-zinc-200 hover:bg-zinc-900";
    };

    return (
        <header className="flex min-h-16 flex-wrap items-center gap-y-2 py-2 border-b border-zinc-800 px-4 sm:px-6 bg-zinc-950/90 backdrop-blur-md sticky top-0 z-50">
            <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
                <div className="flex items-center gap-3">
                    <div className="h-6 w-6 rounded bg-gradient-to-br from-red-500 to-yellow-500" />
                    <h1 className="text-lg font-bold tracking-tight text-white">Lego Sorter</h1>
                </div>

                <nav className="flex flex-wrap items-center gap-1 sm:pl-6 sm:border-l border-zinc-800">
                    <Link
                        href="/"
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${isActive("/")}`}
                    >
                        Workflow
                    </Link>
                    <Link
                        href="/live"
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${isActive("/live")}`}
                    >
                        Live View
                    </Link>
                    <Link
                        href="/inventory"
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${isActive("/inventory")}`}
                    >
                        Inventory
                    </Link>
                    <Link
                        href="/capture"
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${isActive("/capture")}`}
                    >
                        Capture Photos
                    </Link>
                    <Link
                        href="/training"
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${isActive("/training")}`}
                    >
                        Training Center
                    </Link>
                    <Link
                        href="/settings"
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${isActive("/settings")}`}
                    >
                        Settings
                    </Link>
                </nav>
            </div>

            <div className="ml-auto flex items-center gap-4">
                {/* Vision API Status */}
                {visionApiHealthy ? (
                    <div className="flex items-center gap-2 px-3 py-1 rounded-full border bg-green-500/10 border-green-500/50">
                        <div className="h-2 w-2 rounded-full bg-green-500" />
                        <span className="text-xs font-medium text-green-400">Vision service online</span>
                    </div>
                ) : (
                    <div className="flex items-center gap-2 px-3 py-1 rounded-full border bg-red-500/10 border-red-500/50">
                        <div className="h-2 w-2 rounded-full bg-red-500 animate-pulse" />
                        <span className="text-xs font-medium text-red-400">Vision service offline</span>
                    </div>
                )}

            </div>
        </header>
    );
}
