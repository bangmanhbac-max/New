import { type FC, useEffect, useId, useMemo, useRef, useState } from 'react';
import { CalendarBlank, CaretLeft, CaretRight } from '@phosphor-icons/react';

/**
 * Custom calendar that replaces the native `<input type="date">`.
 *
 * The native date field renders a platform-owned picker button and month
 * grid that ignore the form's teal/slate palette, so it is replaced by this
 * button + popover. The value contract is deliberately unchanged: the picker
 * emits the same `YYYY-MM-DD` string a native date input would have emitted,
 * so the wire format, the `patientSchema` check and every `dob` consumer
 * (`formatDob`, `ageFrom`) keep working untouched.
 *
 * Behaviour kept on par with what the native control guaranteed:
 *
 * - the trigger is a real `<button>` with `aria-haspopup="dialog"`, so it is
 *   reachable by keyboard and announced correctly;
 * - the popup is a `role="grid"` with `role="gridcell"` days and a roving
 *   `tabIndex`, so a keyboard user lands on exactly one day;
 * - `Escape` closes and returns focus to the trigger, `Enter`/`Space` selects,
 *   arrows move by day/week, `PageUp`/`PageDown` move by month/year,
 *   `Home`/`End` jump to the start/end of the week;
 * - clicking outside closes.
 */

const MONTH_NAMES = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
] as const;

/** Monday-first, matching ISO-8601. */
const WEEKDAY_LABELS = ['Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su'] as const;

interface DatePickerProps {
  /** DOM id for the trigger, so `<label htmlFor>` keeps working. */
  id: string;
  /** Text shown in the trigger when no date is selected. */
  placeholder?: string;
  /** `YYYY-MM-DD`, or empty for "nothing selected". */
  value: string;
  invalid?: boolean;
  /** Earliest selectable day, inclusive. Defaults to 130 years ago. */
  min?: Date;
  /** Latest selectable day, inclusive. Defaults to today. */
  max?: Date;
  /**
   * Accessible name for the trigger, for call sites that have no visible
   * `<label htmlFor>`.
   */
  ariaLabel?: string;
  onChange: (value: string) => void;
}

export const DatePicker: FC<DatePickerProps> = ({
  id,
  placeholder = 'Select date...',
  value,
  invalid = false,
  min,
  max,
  ariaLabel,
  onChange,
}) => {
  const [open, setOpen] = useState(false);
  const [activeIso, setActiveIso] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const dayRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const dialogId = useId();

  // Bounds are inclusive `YYYY-MM-DD` strings. Zero-padded, so a plain
  // lexicographic compare is a correct chronological compare.
  const minIso = useMemo(() => toIso(startOfDay(min ?? yearsAgo(130))), [min]);
  const maxIso = useMemo(() => toIso(startOfDay(max ?? new Date())), [max]);

  const selected = value ? fromIso(value) : null;

  // The month on screen. Defaults to the selected month, else today.
  const [view, setView] = useState(() => {
    const base = selected ?? clampToRange(new Date(), minIso, maxIso);
    return { year: base.getFullYear(), month: base.getMonth() };
  });

  // Re-centre the calendar when the popover opens so it never shows a stale
  // month relative to what the trigger displays.
  useEffect(() => {
    if (!open) return;
    const base = selected ?? clampToRange(new Date(), minIso, maxIso);
    setView({ year: base.getFullYear(), month: base.getMonth() });
    const focusIso = value && isWithin(value, minIso, maxIso) ? value : toIso(base);
    setActiveIso(focusIso);
    // `requestAnimationFrame` so the grid has rendered before focusing a cell.
    const raf = requestAnimationFrame(() => dayRefs.current[focusIso]?.focus());
    return () => cancelAnimationFrame(raf);
    // Intentionally keyed on `open` alone: `selected`/`minIso`/`maxIso` are
    // read fresh each time the popover opens, which is the only moment the
    // calendar needs to re-centre.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  // Close on outside click. `pointerdown` fires before a day cell's own click
  // handler, so a selection still registers before the popover unmounts.
  useEffect(() => {
    if (!open) return;
    function onPointerDown(event: PointerEvent) {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [open]);

  function close(returnFocus: boolean) {
    setOpen(false);
    if (returnFocus) triggerRef.current?.focus();
  }

  function commit(iso: string) {
    if (!isWithin(iso, minIso, maxIso)) return;
    onChange(iso);
    close(true);
  }

  function moveActive(next: Date) {
    const iso = toIso(clampToRange(next, minIso, maxIso));
    setActiveIso(iso);
    setView({ year: Number(iso.slice(0, 4)), month: Number(iso.slice(5, 7)) - 1 });
    // The grid re-renders with the new cell as the tab stop; focus it after.
    requestAnimationFrame(() => dayRefs.current[iso]?.focus());
  }

  function handleGridKeyDown(event: React.KeyboardEvent) {
    const anchor = activeIso ? fromIso(activeIso) : new Date();
    if (!anchor) return;

    switch (event.key) {
      case 'ArrowLeft':
      case 'ArrowRight':
      case 'ArrowUp':
      case 'ArrowDown': {
        event.preventDefault();
        const step = {
          ArrowLeft: -1,
          ArrowRight: 1,
          ArrowUp: -7,
          ArrowDown: 7,
        }[event.key as 'ArrowLeft' | 'ArrowRight' | 'ArrowUp' | 'ArrowDown'];
        const next = new Date(anchor);
        next.setDate(next.getDate() + step);
        moveActive(next);
        break;
      }
      case 'Home': {
        event.preventDefault();
        const next = new Date(anchor);
        // Monday-first: `getDay()` 0 = Sunday, so shift to -1..6.
        next.setDate(next.getDate() - ((next.getDay() + 6) % 7));
        moveActive(next);
        break;
      }
      case 'End': {
        event.preventDefault();
        const next = new Date(anchor);
        next.setDate(next.getDate() + (6 - ((next.getDay() + 6) % 7)));
        moveActive(next);
        break;
      }
      case 'PageUp':
      case 'PageDown': {
        event.preventDefault();
        const next = new Date(anchor);
        // PageUp / PageDown move by a month; with Shift they move by a year.
        if (event.shiftKey) next.setFullYear(next.getFullYear() + (event.key === 'PageUp' ? -1 : 1));
        else next.setMonth(next.getMonth() + (event.key === 'PageUp' ? -1 : 1));
        moveActive(next);
        break;
      }
      case 'Enter':
      case ' ':
        event.preventDefault();
        if (activeIso) commit(activeIso);
        break;
      case 'Escape':
        event.preventDefault();
        close(true);
        break;
      case 'Tab':
        // Let focus move on naturally, but do not leave an orphaned popup.
        setOpen(false);
        break;
      default:
        break;
    }
  }

  function handleTriggerKeyDown(event: React.KeyboardEvent) {
    if (event.key === 'ArrowDown' || event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      setOpen(true);
    }
  }

  function shiftMonth(delta: number) {
    setView((v) => {
      const next = new Date(v.year, v.month + delta, 1);
      return { year: next.getFullYear(), month: next.getMonth() };
    });
  }

  const cells = buildMonthGrid(view.year, view.month);

  return (
    <div ref={rootRef} className="relative">
      <button
        ref={triggerRef}
        id={id}
        type="button"
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? dialogId : undefined}
        aria-invalid={invalid || undefined}
        aria-label={ariaLabel}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={handleTriggerKeyDown}
        className={triggerClass(invalid)}
      >
        <span
          className={[
            'truncate text-left',
            selected ? 'text-slate-900' : 'text-slate-400',
          ].join(' ')}
        >
          {selected ? formatDate(selected) : placeholder}
        </span>
        <CalendarBlank
          size={16}
          aria-hidden="true"
          className="shrink-0 text-slate-400"
        />
      </button>

      {open && (
        <div
          id={dialogId}
          role="dialog"
          aria-label="Choose date"
          className="absolute z-20 mt-1.5 w-full rounded-xl border border-slate-200 bg-white p-3 shadow-lg"
        >
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => shiftMonth(-1)}
              aria-label="Previous month"
              className="rounded-lg p-1.5 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
            >
              <CaretLeft size={16} />
            </button>
            <div
              aria-live="polite"
              className="text-sm font-medium text-slate-900"
            >
              {MONTH_NAMES[view.month]} {view.year}
            </div>
            <button
              type="button"
              onClick={() => shiftMonth(1)}
              aria-label="Next month"
              className="rounded-lg p-1.5 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
            >
              <CaretRight size={16} />
            </button>
          </div>

          <div
            role="grid"
            aria-label={`${MONTH_NAMES[view.month]} ${view.year}`}
            className="mt-3"
            onKeyDown={handleGridKeyDown}
          >
            <div role="row" className="grid grid-cols-7">
              {WEEKDAY_LABELS.map((label) => (
                <div
                  key={label}
                  role="columnheader"
                  aria-label={label}
                  className="pb-1 text-center text-[0.6875rem] font-medium uppercase tracking-wide text-slate-400"
                >
                  {label}
                </div>
              ))}
            </div>

            <div className="grid grid-cols-7 gap-y-1">
              {cells.map((date, index) => {
                if (!date) {
                  return <div key={`pad-${index}`} role="gridcell" aria-hidden="true" />;
                }
                const iso = toIso(date);
                const isSelectable = isWithin(iso, minIso, maxIso);
                const isSelected = iso === value;
                const isToday = iso === toIso(new Date());
                const isActive = iso === activeIso;

                return (
                  <div key={iso} role="gridcell" className="flex min-w-0">
                    <button
                      ref={(node) => {
                        dayRefs.current[iso] = node;
                      }}
                      type="button"
                      // Roving tab stop: only the active day is tabbable.
                      tabIndex={isActive ? 0 : -1}
                      disabled={!isSelectable}
                      aria-selected={isSelected}
                      aria-current={isToday ? 'date' : undefined}
                      onClick={() => commit(iso)}
                      onFocus={() => setActiveIso(iso)}
                      className={dayClass(isSelected, isActive, isToday, isSelectable)}
                    >
                      {date.getDate()}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-2 flex items-center justify-between border-t border-slate-100 pt-2">
            <button
              type="button"
              onClick={() => {
                const today = clampToRange(new Date(), minIso, maxIso);
                moveActive(today);
              }}
              className="rounded-lg px-2 py-1 text-xs font-medium text-teal-700 transition-colors hover:bg-teal-50"
            >
              Today
            </button>
            {value && (
              <button
                type="button"
                onClick={() => {
                  onChange('');
                  close(true);
                }}
                className="rounded-lg px-2 py-1 text-xs font-medium text-slate-500 transition-colors hover:bg-slate-100"
              >
                Clear
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

/* ------------------------------ date helpers ----------------------------- */

/**
 * Serialize a `Date` to `YYYY-MM-DD` using *local* calendar fields.
 *
 * `toISOString()` is deliberately avoided: it converts to UTC first, which
 * shifts the day backwards for anyone west of Greenwich and would write a
 * date the operator never picked.
 */
function toIso(date: Date): string {
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  return `${date.getFullYear()}-${month}-${day}`;
}

/**
 * Parse `YYYY-MM-DD` into a local-midnight `Date`.
 *
 * Returns `null` for anything malformed *and* for impossible dates such as
 * `1990-02-31`, which `new Date(1990, 1, 31)` would silently roll forward
 * into March. The round-trip check is what catches that.
 */
function fromIso(value: string): Date | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value);
  if (!match) return null;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const date = new Date(year, month - 1, day);
  if (
    date.getFullYear() !== year ||
    date.getMonth() !== month - 1 ||
    date.getDate() !== day
  ) {
    return null;
  }
  return date;
}

function startOfDay(date: Date): Date {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate());
}

function yearsAgo(years: number): Date {
  const date = new Date();
  date.setFullYear(date.getFullYear() - years);
  return startOfDay(date);
}

function isWithin(iso: string, minIso: string, maxIso: string): boolean {
  return iso >= minIso && iso <= maxIso;
}

/** Pull `date` inside `[min, max]`, picking the nearer bound when outside. */
function clampToRange(date: Date, minIso: string, maxIso: string): Date {
  const iso = toIso(date);
  if (iso < minIso) return fromIso(minIso) ?? date;
  if (iso > maxIso) return fromIso(maxIso) ?? date;
  return startOfDay(date);
}

/** Leading blanks for the offset into the month, then every day, padded to whole weeks. */
function buildMonthGrid(year: number, month: number): (Date | null)[] {
  const first = new Date(year, month, 1);
  const leadingBlanks = (first.getDay() + 6) % 7;
  const daysInMonth = new Date(year, month + 1, 0).getDate();

  const cells: (Date | null)[] = Array.from(
    { length: leadingBlanks },
    () => null,
  );
  for (let day = 1; day <= daysInMonth; day++) {
    cells.push(new Date(year, month, day));
  }
  while (cells.length % 7 !== 0) cells.push(null);
  return cells;
}

function formatDate(date: Date): string {
  return `${date.getDate()} ${MONTH_NAMES[date.getMonth()]} ${date.getFullYear()}`;
}

/* -------------------------------- styling -------------------------------- */

function triggerClass(invalid: boolean): string {
  return [
    'flex w-full items-center justify-between gap-2 rounded-lg border bg-white px-3 py-2.5',
    'text-sm transition-colors',
    'focus:outline-none focus:ring-2',
    invalid
      ? 'border-red-300 focus:border-red-500 focus:ring-red-500/20'
      : 'border-slate-300 hover:border-slate-400 focus:border-teal-500 focus:ring-teal-500/20',
  ].join(' ');
}

function dayClass(
  isSelected: boolean,
  isActive: boolean,
  isToday: boolean,
  isSelectable: boolean,
): string {
  return [
    'flex h-9 w-full min-w-0 items-center justify-center rounded-lg text-sm tabular-nums transition-colors',
    'disabled:cursor-not-allowed disabled:text-slate-300',
    isSelected
      ? 'bg-teal-600 font-medium text-white'
      : isActive
        ? 'bg-teal-50 font-medium text-teal-900'
        : 'text-slate-700 hover:bg-slate-100',
    // A ring marks today only when it is not already highlighted by the
    // selected or active state, so the three cues never stack up.
    isToday && !isSelected && !isActive
      ? 'ring-1 ring-inset ring-teal-500/60'
      : '',
    isSelectable ? '' : 'pointer-events-none',
  ].join(' ');
}