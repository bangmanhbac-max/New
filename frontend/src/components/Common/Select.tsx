import { type FC, useEffect, useId, useRef, useState } from 'react';
import { CaretDown, Check } from '@phosphor-icons/react';

/**
 * Custom listbox that replaces the native `<select>`.
 *
 * The native control renders a platform-owned chevron that ignores the
 * form's teal/slate palette, so it is suppressed with `appearance-none` and
 * replaced by this button + popover. Behaviour is deliberately kept to what
 * the native control guaranteed:
 *
 * - the trigger is a real `<button>` with `aria-haspopup="listbox"`, so it
 *   is reachable by keyboard and announced correctly;
 * - the popover is a `role="listbox"` whose options are `role="option"`;
 * - `Escape` closes, `Enter`/`Space` toggles, `ArrowUp`/`ArrowDown` move the
 *   active option, `Home`/`End` jump to the ends;
 * - clicking outside closes;
 * - the selected value is still submitted through the form's `onChange`.
 */

export interface SelectOption {
  value: string;
  label: string;
}

interface SelectProps {
  /** DOM id for the trigger, so `<label htmlFor>` keeps working. */
  id: string;
  /** Text shown in the trigger when nothing is selected. */
  placeholder: string;
  value: string;
  options: SelectOption[];
  invalid?: boolean;
  /**
   * Accessible name for the trigger, for call sites that have no visible
   * `<label htmlFor>`. The listbox inherits it through `aria-labelledby`.
   */
  ariaLabel?: string;
  onChange: (value: string) => void;
}

export const Select: FC<SelectProps> = ({
  id,
  placeholder,
  value,
  options,
  invalid = false,
  ariaLabel,
  onChange,
}) => {
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const listboxId = useId();

  const selectedIndex = options.findIndex((o) => o.value === value);
  const selected = selectedIndex === -1 ? null : options[selectedIndex];

  // Close on outside click. `pointerdown` fires before the option's own click
  // handler, so the menu stays open long enough for a selection to register.
  useEffect(() => {
    if (!open) return;
    function onPointerDown(event: PointerEvent) {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [open]);

  // Keep the active option in sync with the current selection when opening.
  useEffect(() => {
    if (open) setActiveIndex(selectedIndex === -1 ? 0 : selectedIndex);
  }, [open, selectedIndex]);

  // Scroll the active option into view during keyboard navigation.
  useEffect(() => {
    if (!open || !listRef.current) return;
    const options_ = listRef.current.querySelectorAll('[role="option"]');
    options_[activeIndex]?.scrollIntoView({ block: 'nearest' });
  }, [open, activeIndex]);

  function commit(index: number) {
    const option = options[index];
    if (!option) return;
    onChange(option.value);
    setOpen(false);
  }

  function handleKeyDown(event: React.KeyboardEvent) {
    switch (event.key) {
      case 'ArrowDown':
        event.preventDefault();
        if (!open) {
          setOpen(true);
        } else {
          setActiveIndex((i) => (i + 1) % options.length);
        }
        break;
      case 'ArrowUp':
        event.preventDefault();
        if (!open) {
          setOpen(true);
        } else {
          setActiveIndex((i) => (i - 1 + options.length) % options.length);
        }
        break;
      case 'Home':
        if (!open) return;
        event.preventDefault();
        setActiveIndex(0);
        break;
      case 'End':
        if (!open) return;
        event.preventDefault();
        setActiveIndex(options.length - 1);
        break;
      case 'Enter':
      case ' ':
        event.preventDefault();
        if (open) {
          commit(activeIndex);
        } else {
          setOpen(true);
        }
        break;
      case 'Escape':
        if (!open) return;
        event.preventDefault();
        setOpen(false);
        break;
      case 'Tab':
        setOpen(false);
        break;
      default:
        break;
    }
  }

  return (
    <div ref={rootRef} className="relative">
      <button
        id={id}
        type="button"
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        aria-invalid={invalid || undefined}
        aria-label={ariaLabel}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={handleKeyDown}
        className={triggerClass(invalid)}
      >
        <span
          className={[
            'truncate text-left',
            selected ? 'text-slate-900' : 'text-slate-400',
          ].join(' ')}
        >
          {selected ? selected.label : placeholder}
        </span>
        <CaretDown
          size={16}
          weight="bold"
          aria-hidden="true"
          className={[
            'shrink-0 transition-transform duration-150',
            open ? 'rotate-180 text-teal-600' : 'text-slate-400',
          ].join(' ')}
        />
      </button>

      {open && (
        <ul
          ref={listRef}
          id={listboxId}
          role="listbox"
          aria-labelledby={ariaLabel ? undefined : id}
          aria-label={ariaLabel}
          className="absolute z-20 mt-1.5 max-h-60 w-full overflow-y-auto rounded-lg border border-slate-200 bg-white py-1 shadow-lg"
        >
          {options.map((option, index) => {
            const isSelected = option.value === value;
            const isActive = index === activeIndex;
            return (
              <li
                key={option.value}
                role="option"
                aria-selected={isSelected}
                onClick={() => commit(index)}
                onMouseEnter={() => setActiveIndex(index)}
                className={[
                  'flex cursor-pointer items-center justify-between gap-2 px-3 py-2 text-sm transition-colors',
                  isActive ? 'bg-teal-50 text-teal-900' : 'text-slate-700',
                ].join(' ')}
              >
                <span className="truncate">{option.label}</span>
                {isSelected && (
                  <Check size={14} weight="bold" className="shrink-0 text-teal-600" />
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
};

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