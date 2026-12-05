import { useState, type FC } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import {
  House,
  Users,
  Gear,
  UserPlus,
  ShieldCheck,
  ScanSmiley,
  SignOut,
  List,
  X,
} from '@phosphor-icons/react';
import { useAuth } from '@/context/AuthContext';

interface NavItem {
  to: string;
  label: string;
  description: string;
  icon: typeof House;
}

const navItems: NavItem[] = [
  {
    to: '/dashboard',
    label: 'Dashboard',
    description: 'Enrollment overview',
    icon: House,
  },
  {
    to: '/patients',
    label: 'Patients',
    description: 'Records and face data',
    icon: Users,
  },
  {
    to: '/register',
    label: 'Register',
    description: 'Enroll a new patient',
    icon: UserPlus,
  },
  {
    to: '/staff',
    label: 'Authorized Staff',
    description: 'Biometric operators & logs',
    icon: ShieldCheck,
  },
  {
    to: '/settings',
    label: 'Settings',
    description: 'Recognition thresholds',
    icon: Gear,
  },
];

export const Sidebar: FC = () => {
  const [isOpen, setIsOpen] = useState(false);
  const location = useLocation();
  const { staff, token, logout } = useAuth();

  const openPatientScanner = () => {
    const url = token
      ? `${__STREAMLIT_URL__}/?mode=recognize&token=${encodeURIComponent(token)}`
      : `${__STREAMLIT_URL__}/?mode=recognize`;
    window.open(url, 'emr-patient-scanner');
  };

  const handleNavClick = () => {
    setIsOpen(false);
  };

  return (
    <>
      {/* Mobile trigger. No inline `display` here: an inline style is
          unlayered and would beat Tailwind's `md:hidden` override. */}
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="fixed top-4 left-4 z-50 rounded-lg border border-slate-200 bg-white p-2 shadow-sm md:hidden"
        aria-label="Toggle navigation menu"
        aria-expanded={isOpen}
      >
        {isOpen ? <X size={24} /> : <List size={24} />}
      </button>

      {isOpen && (
        <div
          onClick={handleNavClick}
          className="fixed inset-0 z-40 bg-slate-900/50 backdrop-blur-sm md:hidden"
        />
      )}

      <nav
        className={[
          'z-50 flex w-64 shrink-0 flex-col border-r border-slate-200 bg-white',
          'transition-transform duration-200 ease-out',
          isOpen ? 'translate-x-0' : '-translate-x-full',
          'md:sticky md:top-0 md:h-dvh md:translate-x-0',
        ].join(' ')}
      >
        <div className="border-b border-slate-200 px-5 py-5">
          <div className="flex items-center gap-3">
            <div className="flex size-10 items-center justify-center rounded-xl bg-teal-600 text-white shadow-sm shadow-teal-600/20">
              <Users size={22} weight="fill" />
            </div>
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold text-slate-900">
                EMR Face ID
              </div>
              <div className="truncate text-xs text-slate-500">
                Face Data Management
              </div>
            </div>
          </div>
        </div>

        <div className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          <p className="px-3 pb-2 text-[0.6875rem] font-semibold uppercase tracking-wider text-slate-400">
            Menu
          </p>
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = location.pathname.startsWith(item.to);
            return (
              <NavLink
                key={item.to}
                to={item.to}
                onClick={handleNavClick}
                className={[
                  'group flex items-start gap-3 rounded-lg px-3 py-2.5 transition-colors',
                  isActive
                    ? 'bg-teal-50 text-teal-700'
                    : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900',
                ].join(' ')}
              >
                <Icon
                  size={20}
                  weight={isActive ? 'fill' : 'regular'}
                  className={[
                    'mt-0.5 shrink-0 transition-colors',
                    isActive
                      ? 'text-teal-600'
                      : 'text-slate-400 group-hover:text-slate-600',
                  ].join(' ')}
                />
                <span className="min-w-0">
                  <span className="block text-sm font-medium">{item.label}</span>
                  <span
                    className={[
                      'block text-xs',
                      isActive ? 'text-teal-600/70' : 'text-slate-400',
                    ].join(' ')}
                  >
                    {item.description}
                  </span>
                </span>
              </NavLink>
            );
          })}
        </div>

        <div className="space-y-3 border-t border-slate-200 px-4 py-4">
          <button
            type="button"
            onClick={openPatientScanner}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-teal-600 px-3 py-2 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-teal-700"
          >
            <ScanSmiley size={16} weight="bold" />
            Launch Patient Scanner
          </button>

          {staff && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2.5">
              <div className="truncate text-xs font-semibold text-slate-900">
                {staff.fullName}
              </div>
              <div className="truncate text-[11px] text-slate-500">
                <span className="uppercase font-medium text-teal-700">{staff.role}</span>
                {' · '}
                {staff.department}
              </div>
              <button
                type="button"
                onClick={logout}
                className="mt-2 inline-flex items-center gap-1.5 text-xs font-medium text-red-600 hover:text-red-700"
              >
                <SignOut size={13} />
                Lock EMR Session
              </button>
            </div>
          )}
        </div>
      </nav>
    </>
  );
};